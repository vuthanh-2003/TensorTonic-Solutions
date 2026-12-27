import numpy as np

def log_loss(y_true: list, y_pred: list) -> float:
    """
    Returns the mean binary log loss.
    """
    y_true = np.clip(np.asarray(y_true), 1e-15, 1-1e-15)
    y_pred = np.clip(np.asarray(y_pred), 1e-15, 1-1e-15)
    cost = round(-np.mean(y_true*np.log(y_pred)+(1-y_true)*np.log(1-y_pred)),4)
    return cost
