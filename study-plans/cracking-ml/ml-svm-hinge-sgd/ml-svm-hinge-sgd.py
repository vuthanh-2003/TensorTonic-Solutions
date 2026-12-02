import numpy as np

def svm_hinge_sgd(X: list, y: list, lr: float, lam: float, n_epochs: int) -> dict:
    """
    Returns fitted parameters and training predictions. Rounding the parameters to 4 decimals is optional.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    n,d = X.shape
    w = np.zeros(d)
    b = 0.0

    for _ in range(n_epochs):
        for i in range(n):
            margin = y[i]*(X[i]@w+b)
            if margin < 1.0:
                w = w-lr*(lam*w - y[i]*X[i])
                b = b + lr*y[i]
            else:
                w = w-lr*lam*w
    scores = X@w + b
    pred = np.where(scores>0,1,-1)
    return {
        "bias": round(float(b),4),
        "predictions": pred.tolist(),
        "weights": np.round(w,4).tolist()
    }
