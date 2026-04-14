# ml-lab

Machine learning fundamentals and research experiments.

## Setup

```bash
# Install dependencies
uv sync

# Run a fundamentals experiment
uv run fundamentals/regression.py

# Explore notebooks
jupyter notebook notebooks/
```

## Fundamentals

Progressive implementations starting from first principles:

- **Linear Models**: Regression, binary and multi-class classification
- **Neural Networks**: MLPs, activation functions, deep networks with normalization
- **Architectures**: AlexNet for CIFAR-10
- **Visualization**: Grad-CAM for interpretability

## Research

Exploratory work on modern architectures:

- **Custom Transformer**: Group Query Attention (GQA), Rotary Position Embedding (RoPE), Mixture of Experts (MoE), manifold constrained hyper-connections (mHC)
- **Activation Analysis**: Qwen3 internal representations
- **Kernel Visualization**: LFM2.5 convolution patterns
- **Quantization**: KV cache compression via polar transformation
