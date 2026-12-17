import numpy as np


def softmax(logit: np.ndarray):
    # [n, 1]
    max_logit = np.max(logit, axis=-1, keepdims=True)
    # [n, d]
    logit = logit - max_logit  # for numerical stability
    # [n, d]
    exp_logit = np.exp(logit)
    return exp_logit / np.sum(exp_logit, axis=-1, keepdims=True)


def mmlu_log_prob_score(log_probs: list, correct_answers: list) -> dict:
    """
    Compute MMLU-style log-probability scoring metrics.
    
    Args:
        log_probs: List of lists, where each inner list contains 
                   log-probabilities for each answer choice
        correct_answers: List of correct answer indices (0-indexed)
    
    Returns:
        Dictionary with 'accuracy', 'predictions', and 'avg_correct_prob'
    """
    # print('hello', flush=True)
    logit = np.array(log_probs, dtype=np.float32)
    correct_answers = np.array(correct_answers, dtype=np.int64)
    # [n]
    predict = np.argmax(logit, axis=-1)
    accuracy = np.mean(predict == correct_answers)

    # print('check 0')
    # [n, d]
    prob = softmax(logit)
    # print('check 1')
    # [n]
    correct_prob = prob[np.arange(predict.shape[0]), correct_answers]

    return {
        'accuracy': accuracy,
        'predictions': predict,
        'avg_correct_prob': np.mean(correct_prob)
    }
