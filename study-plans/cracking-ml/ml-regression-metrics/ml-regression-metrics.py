import numpy as np

def regression_metrics(y_true: list, y_pred: list) -> dict:
    """
    Returns MSE, MAE, and R-squared in a dictionary.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    residuals = y_true - y_pred
    mean_true = np.mean(y_true)
    squared_error = 0.0
    absolute_error = 0.0
    total = 0.0
    for value, residual in zip(y_true, residuals):
        squared_error += residual ** 2
        absolute_error += abs(residual)
        total += (value - mean_true) ** 2
    n = len(residuals)
    r2 = 0.0 if np.all(y_true == y_true[0]) or total == 0.0 else 1.0 - squared_error / total
    return {
        "mse": round(float(squared_error / n), 4),
        "mae": round(float(absolute_error / n), 4),
        "r2": round(float(r2), 4),
    }
