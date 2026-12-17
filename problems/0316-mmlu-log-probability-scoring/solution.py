import torch

def mmlu_log_prob_score(log_probs: list, correct_answers: list) -> dict:
    """
    Compute MMLU-style log-probability scoring metrics using PyTorch.
    
    Args:
        log_probs: List of lists, where each inner list contains 
                   log-probabilities for each answer choice
        correct_answers: List of correct answer indices (0-indexed)
    
    Returns:
        Dictionary with 'accuracy', 'predictions', and 'avg_correct_prob'
    """
    ligit = torch.as_tensor(log_probs)
    correct_answers = torch.as_tensor(correct_answers, dtype=torch.int64)
    # [n]
    predict = torch.argmax(ligit, dim=-1)
    acc = torch.mean((predict == correct_answers).float()).item()
    # [n, d]
    prob = torch.softmax(ligit, dim=-1)
    correct_prob = prob[torch.arange(prob.shape[0]), correct_answers]

    return {
        'accuracy': acc, 
        'predictions': predict.tolist(),
        'avg_correct_prob': correct_prob.mean()
    }