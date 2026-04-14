import os

import torch
import tqdm
import wandb

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

class AlexNet(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # input images are 32x32x3
        self.conv1 = torch.nn.Conv2d(3,64,kernel_size=3,padding=1) # ouput is 32x32x64
        self.act1 = torch.nn.ReLU()
        self.norm1 = torch.nn.BatchNorm2d(64)
        self.pool1 = torch.nn.MaxPool2d(2)
        self.conv2 = torch.nn.Conv2d(64,256,kernel_size=3,padding=1) # ouput is 16x16x256
        self.act2 = torch.nn.ReLU()
        self.norm2 = torch.nn.BatchNorm2d(256)
        self.pool3 = torch.nn.MaxPool2d(2)
        self.conv3 = torch.nn.Conv2d(256,1024,kernel_size=3,padding=1) # ouput is 8x8x1024
        self.norm3 = torch.nn.BatchNorm2d(1024)
        self.act3 = torch.nn.ReLU()
        self.conv4 = torch.nn.Conv2d(1024,1024,kernel_size=3,padding=1) # ouput is 8x8x1024 (residual-friendly)
        self.norm4 = torch.nn.BatchNorm2d(1024)
        self.act4 = torch.nn.ReLU()
        self.pool4 = torch.nn.MaxPool2d(2) # 8x8 -> 4x4
        self.conv5 = torch.nn.Conv2d(1024,2048,kernel_size=2,padding=0) # ouput is 3x3x2048
        self.act5 = torch.nn.ReLU()
        # self.linears = torch.nn.ModuleList([
        #     torch.nn.Linear(3*3*2048, 4096), torch.nn.ReLU(), torch.nn.Dropout(0.5),
        #     torch.nn.Linear(4096, 4096), torch.nn.ReLU(), torch.nn.Dropout(0.5),
        #     torch.nn.Linear(4096, 10),
        # ])
        self.gap = torch.nn.AdaptiveAvgPool2d(1) # output is 1x1x2048
        self.linear = torch.nn.Linear(2048, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x = self.conv1(x)
        x = self.act1(x)
        x = self.norm1(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.act2(x)
        x = self.norm2(x)
        x = self.pool3(x)
        x = self.conv3(x)
        x = self.norm3(x)
        x = self.act3(x)
        residual = x
        x = self.conv4(x)
        x = self.norm4(x)
        x = x + residual
        x = self.act4(x)
        x = self.pool4(x)
        x = self.conv5(x)
        x = self.act5(x)
        x = self.gap(x)
        x = x.view(B, -1)
        x = self.linear(x)
        return x


def evaluate(model: AlexNet, loader: DataLoader) -> tuple[float, float]:
    model.eval()
    correct = 0
    total = 0
    total_loss = 0.0
    with torch.no_grad():
        for x, y in loader:
            logits = model(x)
            total_loss += torch.nn.functional.cross_entropy(logits, y, reduction="sum").item()
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.shape[0]
    return total_loss / total, correct / total


def main() -> None:
    if not os.environ.get("WANDB_API_KEY"):
        env_path = os.path.join(os.path.dirname(__file__), "..", "shiraz", ".env")
        if os.path.exists(env_path):
            with open(env_path) as f:
                for line in f:
                    if line.startswith("WANDB_API_KEY="):
                        os.environ["WANDB_API_KEY"] = line.strip().split("=", 1)[1]

    n_epochs = 7
    batch_size = 1024
    lr = 2e-3

    dropout = 0.5
    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)

    wandb.init(
        project="ml-fundamentals",
        entity="zw1schenraum",
        config={
            "model": "AlexNet",
            "dataset": "CIFAR-10",
            "epochs": n_epochs,
            "batch_size": batch_size,
            "lr": lr,
            "optimizer": "AdamW",
            "dropout": dropout,
            "scheduler": "cosine",
            "warmup_epochs": 1,
        },
    )

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    train_data = datasets.CIFAR10(root="data", train=True, download=True, transform=transform)
    test_data = datasets.CIFAR10(root="data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    model = AlexNet()
    wandb.watch(model, log="all", log_freq=100)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    steps_per_epoch = len(train_loader)
    total_steps = n_epochs * steps_per_epoch
    warmup_steps = steps_per_epoch  # 1 epoch of warmup
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, total_iters=warmup_steps)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps)
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])

    for epoch in range(n_epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for x, y in tqdm.tqdm(train_loader, desc=f"Epoch {epoch+1}/{n_epochs}"):
            y_pred = model(x)
            loss = torch.nn.functional.cross_entropy(y_pred, y)

            model.zero_grad()
            loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float("inf"))

            optimizer.step()

            batch_acc = (y_pred.argmax(dim=1) == y).float().mean().item()
            wandb.log({
                "train/batch_loss": loss.item(),
                "train/batch_accuracy": batch_acc,
                "train/grad_norm": grad_norm.item(),
                "train/lr": optimizer.param_groups[0]["lr"],
            })
            scheduler.step()
            epoch_loss += loss.item()
            n_batches += 1

        avg_train_loss = epoch_loss / n_batches
        test_loss, test_acc = evaluate(model, test_loader)

        wandb.log({
            "train/epoch_loss": avg_train_loss,
            "test/loss": test_loss,
            "test/accuracy": test_acc,
        })

        print(f"Epoch {epoch+1}: train_loss={avg_train_loss:.4f} test_loss={test_loss:.4f} test_acc={test_acc:.4f}")

        checkpoint_path = os.path.join(checkpoint_dir, f"epoch_{epoch+1}.pt")
        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": avg_train_loss,
            "test_loss": test_loss,
            "test_accuracy": test_acc,
        }, checkpoint_path)

    wandb.finish()


if __name__ == "__main__":
    main()