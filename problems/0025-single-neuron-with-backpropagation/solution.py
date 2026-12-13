import torch
import torch.nn as nn


def sigmod(x: torch.Tensor) -> torch.Tensor:
    return 1 / (1 + torch.exp(-x))

def train_neuron(features: torch.Tensor, labels: torch.Tensor, initial_weights: torch.Tensor, initial_bias: float, learning_rate: float, epochs: int) -> tuple[list[float], float, list[float]]:
    """
    Simulates a single neuron with sigmoid activation and trains it using
    backpropagation with MSE loss via SGD.

    Args:
        features: Input feature tensor of shape (n_samples, n_features)
        labels: Binary label tensor of shape (n_samples,)
        initial_weights: Initial weight tensor of shape (n_features,)
        initial_bias: Initial bias scalar
        learning_rate: Learning rate for SGD
        epochs: Number of training epochs

    Returns:
        Tuple of (updated_weights, updated_bias, mse_values) all rounded to 4 decimal places
    """
    # Your code here
    weights = initial_weights
    bias = initial_bias
    B, n = features.shape
    mse = []
    for _ in range(epochs):
        # [B]
        sig = sigmod(features @ weights + bias)
        
        mse_loss = torch.sum((labels - sig) ** 2) / B
        mse.append(mse_loss.item())
        # [n]
        grad_w = -2/B * (labels - sig) @ torch.diag(sig * (1-sig)) @ features
        # (,)
        grad_b = -2/B * (labels - sig) @ torch.diag(sig * (1-sig)) @ torch.ones(B)
        weights -= learning_rate * grad_w
        bias -= learning_rate * grad_b

    return weights.tolist(), bias.item(), mse

