import numpy as np

def perceptron(X: list, y: list, lr: float = 0.1, epochs: int = 100) -> tuple:
    """
    Returns the trained weight list and bias.
    """
    X = np.asarray(X, dtype = np.float64)
    y = np.asarray(y)
    w = np.zeros(X.shape[1])
    b = 0.0
    for epoch in range(epochs):
        for i in range(X.shape[0]):
            z = w.T@X[i] + b
            pred = 1 if z >= 0 else 0
            e = y[i] - pred
            w += lr*e*X[i]
            b += lr*e
    return (w.tolist(),b.tolist())
    
