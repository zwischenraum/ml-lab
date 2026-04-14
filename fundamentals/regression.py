import torch
import matplotlib.pyplot as plt

DEVICE = "mps"
seed = 42
torch.manual_seed(seed)

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.randn(2), requires_grad=True)
        self.b = torch.nn.Parameter(torch.randn(1), requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w @ x + self.b

def f(x: torch.Tensor) -> torch.Tensor:
    d1, _ = x.shape
    assert d1 == 2
    return torch.Tensor([3, -2]) @ x + 0.5 + torch.randn(1)


def generate_labels(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randn((2, n))
    y = f(x)
    return x, y

def mse(y: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    return (y-y_pred).pow(2).mean()

def train(lr: float, n_epochs: int, x: torch.Tensor, y: torch.Tensor) -> list[float]:
    model = Model()

    losses = []
    for epoch in range(n_epochs):
        y_pred = model(x)
        loss = mse(y, y_pred)

        print(f"epoch {epoch}: loss: {loss.item():.4f}")
        losses.append(loss.item())

        model.zero_grad()
        loss.backward()

        with torch.no_grad():
            assert model.w.grad is not None
            assert model.b.grad is not None
            model.w -= lr * model.w.grad
            model.b -= lr * model.b.grad

    return losses


if __name__ == "__main__":
    n_labels = 1000
    x, y = generate_labels(n_labels)

    for lr, n_epochs in [(1e-2, 1000), (1e-3, 10000)]:
        losses = train(lr, n_epochs, x, y)
        plt.plot(losses, label=f"lr={lr}")

    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.show()
