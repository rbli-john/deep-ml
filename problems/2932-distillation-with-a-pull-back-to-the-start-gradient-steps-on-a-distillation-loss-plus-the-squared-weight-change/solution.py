import numpy as np


def pass_loss(W, W0, X, teacher, lam=1.0):
    """Return (kd, penalty, total): MSE to the teacher, lam * ||W - W0||^2, and their sum, rounded to 6 decimals."""
    if W.ndim != 2 or W0.ndim != 2 or X.ndim != 2 or teacher.ndim != 2:
        raise ValueError()
    N, d = X.shape
    _, k = W.shape
    if W.shape != (d, k) or W0.shape != (d, k) or teacher.shape != (N, k):
        raise ValueError()
    
    l_kd = np.sum((X @ W - teacher) ** 2) / (N * k)
    penalty = lam * np.sum((W - W0) ** 2)
    return l_kd.item(), penalty.item(), (l_kd + penalty).item()


def pass_gradient(W, W0, X, teacher, lam=1.0):
    """Return the gradient of the pass loss with respect to W, shape (d, k)."""
    if W.ndim != 2 or W0.ndim !=2 or X.ndim != 2 or teacher.ndim != 2:
        raise ValueError()
    d, k = W.shape
    N, _ = X.shape
    if W.shape != (d, k) or W0.shape != (d, k) or teacher.shape != (N, k):
        raise ValueError()
    return 2 / (N*k) * X.T @ (X@W-teacher) + 2 * lam * (W - W0)


def distill_pass(W0, X, teacher, lr, steps, lam=1.0):
    """Gradient descent from W0; return (W, history) with steps + 1 entries of pass_loss."""
    if lr <=0 or lam < 0 or steps < 0 or not isinstance(steps, int):
        raise ValueError()
    W = W0
    loss_history = [pass_loss(W, W0, X, teacher, lam)]
    for step in range(steps):
        grad = pass_gradient(W, W0, X, teacher, lam)
        W = W - lr * grad
        loss_history.append(pass_loss(W, W0, X, teacher, lam))
    return W, loss_history
