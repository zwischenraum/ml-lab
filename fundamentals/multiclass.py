import torch
from torch.distributions import MultivariateNormal
import torch.nn.functional as F
import numpy as np
from fundamentals.binary import Linear
import matplotlib.pyplot as plt

def create_dataset(n: list) -> tuple[torch.Tensor, torch.Tensor]:
    n_classes = len(n)

    r = np.sqrt(2)*2
    x = []
    y = []
    for i in range(n_classes):
        phi = 2*np.pi / n_classes * i
        center = torch.Tensor([r*np.cos(phi),r*np.sin(phi)])
        cov = torch.eye(2)

        x.append(MultivariateNormal(center, cov).sample((n[i],)))
        y.append(torch.ones((n[i],))*i)


    x_all = torch.cat(x, dim=0)
    y_all = torch.cat(y, dim=0).to(torch.int64)

    perm = torch.randperm(np.sum(n))

    return x_all[perm], y_all[perm]

def test(linear: Linear) -> None:
    n = [100, 100, 100, 400]
    x, y = create_dataset(n)

    with torch.no_grad():
        logits = linear(x)
        y_pred = torch.argmax(logits, dim=1)

    acc = (y_pred == y).float().mean()
    print(f"accuracy: {acc:.3f}")

def main() -> None:
    n = [100, 100, 100, 400]
    x, y = create_dataset(n)
    n_classes = len(n)

    n_epochs = 30000
    linear = Linear(2,n_classes)

    optimizer = torch.optim.SGD(linear.parameters(), lr=1e-4)
    for epoch in range(n_epochs):
        logits = linear(x)
        loss = F.cross_entropy(logits, y)

        linear.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 1000 == 0:
            print(f"epoch: {epoch}, loss: {loss:.3f}")

    test(linear)
        

if __name__ == "__main__":
    main()