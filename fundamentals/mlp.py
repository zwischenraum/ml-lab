from typing import Literal

import torch
import matplotlib.pyplot as plt
from fundamentals.binary import Linear
import torch.nn.functional as F

torch.manual_seed(42)

class MLP(torch.nn.Module):
    def __init__(self, i:int, o: int, activation: Literal["relu", "tanh", "silu", "sigmoid"]):
        super().__init__()
        intermediate = 10
        self.up = Linear(i,intermediate)
        self.down = Linear(intermediate, o)
        if activation == "tanh":
            self.activation = torch.nn.Tanh()
        elif activation == "relu":
            self.activation = torch.nn.ReLU()
        elif activation == "silu":
            self.activation = torch.nn.SiLU()
        elif activation == "sigmoid":
            self.activation = torch.nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_up = self.up(x)
        x_act = self.activation(x_up)
        x_down = self.down(x_act)
        
        return x_down

def xor(x: torch.Tensor) -> torch.Tensor:
    assert x.shape[1] == 2
    return (x[:,0] > 0).float() * (x[:,1] < 0).float() + (x[:,0] < 0).float() * (x[:,1] > 0).float()

def generate_dataset(n_samples: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.rand((n_samples,2))*2 - 1
    y = xor(x)
    return x, y

def test(linear: MLP, x: torch.Tensor, y: torch.Tensor) -> None:
    y_pred = linear(x)
    y_pred_labels = (torch.sigmoid(y_pred.squeeze()) > 0.5).float()

    accuracy = (y_pred_labels == y).float().mean()
    print(f"accuracy: {accuracy}")

    tp = ((y_pred_labels == 1) & (y == 1)).sum().float()
    fp = ((y_pred_labels == 1) & (y == 0)).sum().float()
    tn = ((y_pred_labels == 0) & (y == 0)).sum().float()
    fn = ((y_pred_labels == 0) & (y == 1)).sum().float()

    precision = tp/(tp+fp)
    recall = tp/(tp+fn)
    f1 = 2*precision*recall / (precision + recall)

    print(f"precision: {precision}")
    print(f"recall: {recall}")
    print(f"f1: {f1}")

def main() -> None:
    n_samples = 5000
    x, y = generate_dataset(n_samples)
    x_test, y_test = generate_dataset(100)

    losses = {}
    all_grad_norms = {}
    _, loss_ax = plt.subplots()
    for activation in ["relu", "tanh", "silu", "sigmoid"]:
        losses[activation] = []
        mlp, grad_norms = train(x, y, activation, losses)
        all_grad_norms[activation] = grad_norms
        test(mlp, x_test, y_test)
        loss_ax.plot(losses[activation], label=activation)

    loss_ax.legend()

    param_names = list(next(iter(all_grad_norms.values())).keys())
    grad_fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    grad_fig.suptitle("Gradient norms")
    for ax, name in zip(axes.flat, param_names):
        for activation, grad_norms in all_grad_norms.items():
            ax.plot(grad_norms[name], label=activation)
        ax.set_title(name)
        ax.set_xlabel("epoch")
        ax.set_ylabel("grad norm")
        ax.set_yscale("log")
        ax.legend()
    grad_fig.tight_layout()

    plt.show()

def train(x: torch.Tensor, y: torch.Tensor, activation: Literal["relu", "tanh", "silu", "sigmoid"], losses: dict[str, list]):
    mlp = MLP(i=2, o=1, activation=activation)
    grad_norms: dict[str, list[float]] = {name: [] for name, _ in mlp.named_parameters()}

    n_epochs = 10000
    optimizer = torch.optim.SGD(mlp.parameters(), lr=3e-3)
    for epoch in range(n_epochs):
        y_pred = mlp(x)
        loss = F.binary_cross_entropy_with_logits(y_pred.squeeze(), y)
        losses[activation].append(loss.data)

        mlp.zero_grad()
        loss.backward()
        for name, param in mlp.named_parameters():
            if param.grad is not None:
                grad_norms[name].append(param.grad.norm().item())

        optimizer.step()

    return mlp, grad_norms

if __name__ == "__main__":
    main()

"""
Multiple linear layers collapse onto a single linear again:
f(x) = W1.x + b1
g(x) = W2.x + b2
f(g(x)) = W1.(W2.x + b2) + b1 = W1.W2.x + (W1.b2 + b1) = W3.x + b3
"""