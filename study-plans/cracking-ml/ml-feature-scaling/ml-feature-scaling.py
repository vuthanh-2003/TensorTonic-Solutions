import numpy as np

def feature_scale(X: list, method: str = "minmax") -> list:
    """
    Scales each feature column independently.
    """
    values = np.asarray(X, dtype=np.float64)
    constant = np.all(values == values[0], axis=0)
    if method == "minmax":
        offset = np.min(values, axis=0)
        denominator = np.max(values, axis=0) - offset
    else:
        offset = np.mean(values, axis=0)
        denominator = np.std(values, axis=0, ddof=0)
    scaled = np.zeros_like(values)
    np.divide(values - offset, denominator, out=scaled, where=~constant & (denominator != 0))
    return [[round(float(value), 4) for value in row] for row in scaled]