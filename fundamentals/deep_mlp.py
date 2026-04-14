import torch
from fundamentals.multiclass import create_dataset
import matplotlib.pyplot as plt
from fundamentals.mlp import MLP

import torch.nn.functional as F

class DeepMLP(torch.nn.Module):
    def __init__(self, i:int, o: int, n_layers: int, activation: str):
        super().__init__()
        intermediate = 128
        self.layers = torch.nn.ModuleList()
        self.layers.append(MLP(i,intermediate, activation=activation))
        for _ in range(n_layers-1):
            self.layers.append(MLP(intermediate, intermediate, activation=activation))
        self.final_layer = MLP(intermediate, o, activation=activation)
        self.norms = torch.nn.ModuleList([torch.nn.RMSNorm(normalized_shape=intermediate) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer, norm in zip(self.layers, self.norms):
            x = layer(x)
            x = norm(x)
        x = self.final_layer(x)
        
        return x

def test(mlp, x, y):
    with torch.no_grad():
        y_pred = mlp(x)
    
    y_pred_label = torch.argmax(y_pred, dim=-1)
    accuracy = (y == y_pred_label).float().mean()
    print(f"accuracy: {accuracy:.3f}")

def main() -> None:
    n = [100, 100, 100, 100]
    n_classes = len(n)
    x, y = create_dataset(n)
    x_test, y_test = create_dataset(n)
    n_epochs = 10000
    n_layers = 50

    mlp = DeepMLP(2, n_classes, n_layers, activation="relu")
    
    optimizer = torch.optim.SGD(mlp.parameters(), lr=1e-3)
    for epoch in range(n_epochs):
        logits = mlp(x)
        loss = F.cross_entropy(logits, y)

        mlp.zero_grad()
        loss.backward()
        optimizer.step()
        print(f"loss: {loss:.3f}")

        if epoch % 1000 == 0:
            # print(f"epoch: {epoch}, loss: {loss:.3f}")
            pass

    test(mlp, x_test, y_test)

if __name__ == "__main__":
    main()