import torch
from transformers import AutoTokenizer

"""Missing:
- mHC
- moe
softmax((Rq q)^T (Rk k))
R_n = (cos(n theta) -sin(n theta))
      (sin(n theta)  cos(n theta))
"""


def rotate(x: torch.Tensor) -> torch.Tensor:
    b, s, n, h = x.shape
    base_freq = 10000

    x0 = x[..., : h // 2]
    x1 = x[..., h // 2 :]

    pos = torch.arange(h // 2)
    freq = torch.pow(base_freq, -2 * pos / h)

    seq_pos = torch.arange(s)
    cos = torch.cos(torch.outer(seq_pos, freq)).view((1, s, 1, -1))
    sin = torch.sin(torch.outer(seq_pos, freq)).view((1, s, 1, -1))
    return torch.cat([cos * x0 - sin * x1, sin * x0 + cos * x1], dim=-1)


class MultiHeadAttention(torch.nn.Module):
    """GQA"""

    def __init__(self, hidden_size: int, num_heads: int, kv_heads: int):
        super().__init__()

        self.num_heads = num_heads
        self.kv_heads = kv_heads
        self.head_dim = hidden_size // num_heads
        self.kv_group_size = num_heads // kv_heads  # number of kv heads per group

        self.q = torch.nn.Linear(hidden_size, num_heads * self.head_dim, bias=False)
        self.k = torch.nn.Linear(hidden_size, kv_heads * self.head_dim, bias=False)
        self.v = torch.nn.Linear(hidden_size, kv_heads * self.head_dim, bias=False)
        self.o = torch.nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, hidden_size = x.shape
        q_proj = self.q(x)  # shape (B,S,H)
        k_proj = self.k(x)  # shape (B,S,H_kv)
        v_proj = self.v(x)  # shape (B,S,H_kv)

        q_proj = q_proj.view(
            batch_size, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)  # shape (B,N,S,H)
        k_proj = k_proj.view(
            batch_size, seq_len, self.kv_heads, self.head_dim
        ).transpose(1, 2)  # shape (B,N_KV,S,H)
        v_proj = v_proj.view(
            batch_size, seq_len, self.kv_heads, self.head_dim
        ).transpose(1, 2)  # shape (B,N_KV,S,H)

        q_proj = rotate(q_proj)
        k_proj = rotate(k_proj)

        k_proj = k_proj.repeat_interleave(self.kv_group_size, dim=1)
        v_proj = v_proj.repeat_interleave(self.kv_group_size, dim=1)

        attention_scores = (
            q_proj
            @ k_proj.transpose(-1, -2)
            / torch.sqrt(torch.Tensor([self.head_dim]))
        )  # shape (B,N,S,S)
        attention = torch.softmax(attention_scores, dim=-1) @ v_proj  # shape (B,N,S,H)

        return self.o(
            attention.transpose(1, 2).reshape(batch_size, seq_len, hidden_size)
        )  # shape (B,S,H)


class MLP(torch.nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        expansion_factor = 4
        self.up = torch.nn.Linear(in_dim, in_dim * expansion_factor)
        self.gate = torch.nn.Linear(in_dim, expansion_factor * in_dim)
        self.activation = torch.nn.ReLU()
        self.down = torch.nn.Linear(in_dim * expansion_factor, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_gate = self.activation(self.gate(x))
        x_up = self.up(x)
        return self.down(x_up * x_gate)


class MoE(torch.nn.Module):
    def __init__(self, num_experts: int, hidden_size: int) -> None:
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.experts = [
            MLP(self.hidden_size, self.hidden_size) for _ in range(num_experts)
        ]
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class DecoderLayer(torch.nn.Module):
    def __init__(self, hidden_size: int, n_streams: int = 4):
        super().__init__()
        self.self_attention = MultiHeadAttention(
            hidden_size=hidden_size, num_heads=8, kv_heads=2
        )
        self.feed_forward = torch.nn.Sequential(
            torch.nn.Linear(hidden_size, hidden_size * 4),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_size * 4, hidden_size),
        )
        self.norm1 = torch.nn.RMSNorm(hidden_size)
        self.norm2 = torch.nn.RMSNorm(hidden_size)

        self.res_hc = torch.nn.Parameter(torch.randn((n_streams, n_streams)))
        self.pre_hc = torch.nn.Parameter(torch.randn(n_streams))
        self.post_hc = torch.nn.Parameter(torch.randn(n_streams))

    @staticmethod
    def sinkhorn(x: torch.Tensor, iters: int) -> torch.Tensor:
        x = x.exp()  # NxN
        for _ in range(iters):
            x = x / x.sum(dim=1, keepdim=True)
            x = x / x.sum(dim=0, keepdim=True)
        return x

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # with hc we have x.shape = (B,S,N,H)
        pre_x = torch.einsum("n,bsnh->bsh", torch.sigmoid(self.pre_hc), x)
        att_x = self.self_attention(self.norm1(pre_x), attention_mask).unsqueeze(2)
        post_x = torch.einsum("n,bsmh->bsnh", 2 * torch.sigmoid(self.post_hc), att_x)

        res_x = torch.einsum("nm,bsmh->bsnh", self.sinkhorn(self.res_hc, iters=20), x)
        att = res_x + post_x  # b, s, n, h

        x = att + self.feed_forward(self.norm2(att))
        return x


class Model(torch.nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.hidden_size = 768
        self.n_streams = 4

        self.embedding = torch.nn.Embedding(vocab_size, embedding_dim=self.hidden_size)
        self.decoder_layer = DecoderLayer(
            hidden_size=self.hidden_size, n_streams=self.n_streams
        )

        self.expand_streams = torch.nn.Parameter(torch.randn(self.n_streams))
        self.collapse_streams = torch.nn.Parameter(torch.randn(self.n_streams))

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        x = self.embedding(input_ids)  # b,s,h
        x = torch.einsum(
            "n,bsmh->bsnh", self.expand_streams, x.unsqueeze(2)
        )  # b, s, n, h
        x = self.decoder_layer(x, attention_mask)  # b, s, n, h
        x = torch.einsum("n,bsnh->bsh", self.collapse_streams, x)  # b, s, h
        x = x @ self.embedding.weight.t()
        return x


def main():
    tokenizer = AutoTokenizer.from_pretrained("LiquidAI/LFM2.5-1.2B-Instruct")
    input_strs = [
        "What is the capital of France?",
        "What is Newtons second law?",
        "How do I get into Berghain?",
    ]
    inputs = tokenizer(input_strs, return_tensors="pt", padding=True)
    vocab_size = tokenizer.vocab_size
    model = Model(vocab_size=vocab_size)
    outputs = model(
        input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]
    )
    print(outputs)


if __name__ == "__main__":
    main()
