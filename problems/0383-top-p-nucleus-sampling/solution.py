import torch
import torch.nn.functional as F

def top_p_sampling(logits: list[float], p: float) -> torch.Tensor:
    """
    Apply top-p (nucleus) sampling to filter a probability distribution.
    
    Args:
        logits: Raw unnormalized scores for each token
        p: Cumulative probability threshold (0 < p <= 1)
    
    Returns:
        Filtered and renormalized probability distribution as a torch.Tensor
    """
    logits = torch.as_tensor(logits)
    probs = F.softmax(logits, dim=-1)
    sorted_probs, sorted_indices = torch.sort(
        probs, descending=True, stable=True
    )
    cum_probs = torch.cumsum(sorted_probs, dim=0)
    mask = cum_probs >= p 
    mask[1:] = mask[:-1].clone()
    mask[0] = False
    sorted_indices_drop = sorted_indices[mask]
    probs[sorted_indices_drop] = 0.0
    probs /= torch.sum(probs)
    return probs