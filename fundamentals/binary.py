import torch
from torch.distributions import MultivariateNormal
import matplotlib.pyplot as plt

def sigmoid(z: torch.Tensor) -> torch.Tensor:
    return 1/(1+torch.exp(-z))

class Linear(torch.nn.Module):
    def __init__(self, i: int, o: int):
        super().__init__()
        self.w = torch.nn.Parameter(data=torch.randn((i, o)), requires_grad=True)
        self.b = torch.nn.Parameter(data=torch.randn((o,)), requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.w + self.b

class LogisticRegression(torch.nn.Module):
    def __init__(self, i: int, o: int) -> None:
        super().__init__()
        self.linear = Linear(i,o)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sigmoid(self.linear(x))


def create_dataset(n_samples: int, imbalance: float = 0.5) -> tuple[torch.Tensor, torch.Tensor]:
    n_1 = int(n_samples * imbalance)
    center_1 = torch.Tensor([1,1])
    cov_1 = torch.eye(2)

    n_2 = n_samples - n_1
    center_2 = torch.Tensor([-1,-1])
    cov_2 = torch.eye(2)

    x1 = MultivariateNormal(center_1, cov_1).sample((n_1,))
    y1 = torch.ones((n_1,))

    x2 = MultivariateNormal(center_2, cov_2).sample((n_2,))
    y2 = torch.zeros((n_2,))

    x = torch.cat([x1, x2], dim=0)
    y = torch.cat([y1, y2], dim=0)

    perm = torch.randperm(n_samples)

    return x[perm], y[perm]

def bce(y: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    assert y.shape == y_pred.shape
    n = y.shape[0]
    return -( y @ torch.log(y_pred) + (1-y) @ torch.log(1-y_pred) ) / n

def test(log_reg: LogisticRegression, decision_threshold: float) -> None:
    n_samples = 1000
    x, y = create_dataset(n_samples)

    with torch.no_grad():
        y_pred = log_reg(x).squeeze()
        y_pred_label = (y_pred > decision_threshold).float()

    acc = (y_pred_label == y).float().mean()
    precision = (y_pred_label * y).sum() / (y_pred_label.sum() + 1e-8)
    recall = (y_pred_label * y).sum() / (y.sum() + 1e-8)
    print(f"accuracy: {acc.item():.4f}")
    print(f"precision: {precision.item():.4f}")
    print(f"recall: {recall.item():.4f}")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))

    ax1.scatter(x[:, 0], x[:, 1], c=y_pred_label, marker="x")
    ax1.set_title("y_pred_label")

    ax2.scatter(x[:, 0], x[:, 1], c=y_pred, marker="x")
    ax2.set_title("y_pred")

    ax3.scatter(x[:, 0], x[:, 1], c=y, marker="x")
    ax3.set_title("y")

    plt.tight_layout()
    plt.show()

def main() -> None:
    n_samples = 2000
    x, y = create_dataset(n_samples, imbalance=0.5)

    log_reg = LogisticRegression(i=2, o=1)

    n_epochs = 10000
    optimizer = torch.optim.SGD(log_reg.parameters(), lr=1e-2)
    for epoch in range(n_epochs):
        y_pred = log_reg(x)
        loss = bce(y,y_pred.squeeze())

        log_reg.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch % 1000 == 0:
            print(f"epoch {epoch}: loss: {loss.item():.4f}")

    test(log_reg, decision_threshold=0.2)

if __name__ == "__main__":
    main()