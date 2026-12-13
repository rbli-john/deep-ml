import torch
import torch.nn.functional as F

def softmax(scores: list[float]) -> list[float]:
    """
    Compute the softmax activation function using PyTorch's built-in API.
    Input:
      - scores: list of floats (logits)
    Returns:
      - list of floats representing the softmax probabilities.
    """
    # Your implementation here
    scores = torch.as_tensor(scores, dtype=torch.float32)
    max_s = torch.max(scores)
    scores -= max_s
    exp_s = torch.exp(scores)
    return (exp_s / torch.sum(exp_s)).tolist()
