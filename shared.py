"""Shared utilities for ML experiments."""

import torch
from torch.distributions import MultivariateNormal
import numpy as np


def create_gaussian_dataset(n_samples: int, imbalance: float = 0.5) -> tuple[torch.Tensor, torch.Tensor]:
    """Create a binary classification dataset with Gaussian distributions.

    Args:
        n_samples: Total number of samples
        imbalance: Ratio of samples from class 1 (0.5 = balanced)

    Returns:
        (x, y) tuple where x is (n_samples, 2) and y is (n_samples,)
    """
    n_1 = int(n_samples * imbalance)
    center_1 = torch.Tensor([1, 1])
    cov_1 = torch.eye(2)

    n_2 = n_samples - n_1
    center_2 = torch.Tensor([-1, -1])
    cov_2 = torch.eye(2)

    x1 = MultivariateNormal(center_1, cov_1).sample((n_1,))
    y1 = torch.ones((n_1,))

    x2 = MultivariateNormal(center_2, cov_2).sample((n_2,))
    y2 = torch.zeros((n_2,))

    x = torch.cat([x1, x2], dim=0)
    y = torch.cat([y1, y2], dim=0)

    perm = torch.randperm(n_samples)
    return x[perm], y[perm]


def create_circular_dataset(n: list) -> tuple[torch.Tensor, torch.Tensor]:
    """Create a multi-class dataset with circular class patterns.

    Args:
        n: List of sample counts per class, e.g., [100, 100, 100, 100]

    Returns:
        (x, y) tuple where x is (sum(n), 2) and y is (sum(n),) as int64
    """
    n_classes = len(n)
    r = np.sqrt(2) * 2
    x = []
    y = []
    for i in range(n_classes):
        phi = 2 * np.pi / n_classes * i
        center = torch.Tensor([r * np.cos(phi), r * np.sin(phi)])
        cov = torch.eye(2)

        x.append(MultivariateNormal(center, cov).sample((n[i],)))
        y.append(torch.ones((n[i],)) * i)

    x_all = torch.cat(x, dim=0)
    y_all = torch.cat(y, dim=0).to(torch.int64)

    perm = torch.randperm(np.sum(n))
    return x_all[perm], y_all[perm]


def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                    epoch: int, checkpoint_dir: str, **metrics) -> str:
    """Save model checkpoint.

    Args:
        model: PyTorch model
        optimizer: PyTorch optimizer
        epoch: Current epoch number
        checkpoint_dir: Directory to save checkpoint
        **metrics: Additional metrics to save (train_loss, test_accuracy, etc.)

    Returns:
        Path to saved checkpoint
    """
    import os
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint_path = f"{checkpoint_dir}/epoch_{epoch}.pt"
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        **metrics
    }, checkpoint_path)
    return checkpoint_path


def load_checkpoint(checkpoint_path: str, model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer | None = None) -> dict:
    """Load model checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file
        model: PyTorch model to load state into
        optimizer: Optional optimizer to load state into

    Returns:
        Checkpoint dictionary with epoch, metrics, etc.
    """
    checkpoint = torch.load(checkpoint_path, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint
