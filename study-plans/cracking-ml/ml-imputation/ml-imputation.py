import numpy as np

def impute(X: list, method: str = "mean") -> list:
    values=np.asarray(X,dtype=np.float64).copy()
    for column in range(values.shape[1]):
        missing=np.isnan(values[:,column]); observed=values[~missing,column]
        if len(observed)==0: fill=0.0
        elif method=="mean": fill=float(np.mean(observed))
        else: fill=float(np.median(observed))
        values[missing,column]=fill
    return [[round(float(value),4) for value in row] for row in values]
