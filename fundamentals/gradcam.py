import sys

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from fundamentals.alexnet_cifar import AlexNet

CONV_LAYERS = ["act1", "act2", "act3", "act4", "act5"]
CIFAR_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def load_model(checkpoint_path: str) -> AlexNet:
    model = AlexNet()
    checkpoint = torch.load(checkpoint_path, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"Loaded checkpoint: epoch {checkpoint['epoch']}, test_acc={checkpoint['test_accuracy']:.4f}")
    return model


def to_img(t: torch.Tensor) -> torch.Tensor:
    """Undo CIFAR normalization."""
    return (t.permute(1, 2, 0) * 0.5 + 0.5).clip(0, 1)


def grad_cam(model: AlexNet, x: torch.Tensor, target_layer: str) -> tuple[torch.Tensor, int]:
    """Compute Grad-CAM heatmap for the predicted class."""
    activation = {}
    gradient = {}

    layer = getattr(model, target_layer)
    layer.register_forward_hook(lambda _m, _i, o: activation.update({"val": o}))
    layer.register_full_backward_hook(lambda _m, gi, _go: gradient.update({"val": gi[0]}))

    logits = model(x)
    pred_class = logits.argmax(dim=1).item()

    model.zero_grad()
    logits[0, pred_class].backward()

    # channel weights = global average pool of gradients
    weights = gradient["val"].squeeze(0).mean(dim=(1, 2))  # (C,)
    cam = (weights[:, None, None] * activation["val"].squeeze(0)).sum(dim=0)  # (H, W)
    cam = F.relu(cam)
    cam = cam / (cam.max() + 1e-8)

    # upsample to input size
    cam = F.interpolate(cam[None, None], size=(32, 32), mode="bilinear", align_corners=False).squeeze()

    return cam.detach(), pred_class


def plot_grad_cam(model: AlexNet, img: torch.Tensor, label: int) -> None:
    """Grad-CAM heatmaps for each conv layer, overlaid on the input."""
    fig, axes = plt.subplots(1, len(CONV_LAYERS) + 1, figsize=(3 * (len(CONV_LAYERS) + 1), 3))

    img_np = to_img(img).numpy()
    axes[0].imshow(img_np)
    axes[0].set_title(f"GT: {CIFAR_CLASSES[label]}")
    axes[0].axis("off")

    for i, layer_name in enumerate(CONV_LAYERS):
        x = img.unsqueeze(0).requires_grad_(True)
        cam, pred = grad_cam(model, x, layer_name)
        cam_np = cam.numpy()

        axes[i + 1].imshow(img_np)
        axes[i + 1].imshow(cam_np, cmap="jet", alpha=0.5)
        title = f"{layer_name}"
        if i == 0:
            title += f"\npred: {CIFAR_CLASSES[pred]}"
        axes[i + 1].set_title(title)
        axes[i + 1].axis("off")

    fig.tight_layout()


def plot_first_layer_filters(model: AlexNet) -> None:
    """Visualize conv1 filters as RGB images."""
    weights = model.conv1.weight.detach()  # (64, 3, 3, 3)
    n = weights.shape[0]
    grid_size = int(n ** 0.5)
    if grid_size * grid_size < n:
        grid_size += 1

    fig, axes = plt.subplots(grid_size, grid_size, figsize=(10, 10))
    fig.suptitle("Conv1 learned filters (3x3 RGB)")
    for i in range(grid_size * grid_size):
        ax = axes[i // grid_size][i % grid_size]
        ax.axis("off")
        if i < n:
            w = weights[i]  # (3, 3, 3)
            w = (w - w.min()) / (w.max() - w.min() + 1e-8)
            ax.imshow(w.permute(1, 2, 0).numpy())
            ax.set_title(f"f{i}", fontsize=7)

    fig.tight_layout()


def main() -> None:
    checkpoint_path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/epoch_8.pt"
    n_images = int(sys.argv[2]) if len(sys.argv) > 2 else 5

    model = load_model(checkpoint_path)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    test_data = datasets.CIFAR10(root="data", train=False, download=True, transform=transform)

    plot_first_layer_filters(model)

    for i in range(n_images):
        img, label = test_data[i]
        plot_grad_cam(model, img, label)

    plt.show()


if __name__ == "__main__":
    main()
