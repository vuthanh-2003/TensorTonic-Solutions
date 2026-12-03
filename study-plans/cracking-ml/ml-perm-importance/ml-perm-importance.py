import numpy as np

def permutation_importance(X: list, y: list, predict_fn, n_repeats: int = 5, seed: int = 42) -> list:
    """
    Returns one permutation importance per feature.
    """
    X = np.asarray(X, dtype = np.float64)
    y = np.asarray(y)
    rng = np.random.RandomState(seed)
    n,d = X.shape
    pred = predict_fn(X)
    acc = np.mean(pred == y)
    result = []
    for j in range(d):
        feat = []
        for repeat in range(n_repeats):
            X_perm = X.copy()
            X_perm[:,j] = rng.permutation(X[:,j])
            pred_moi = predict_fn(X_perm)
            acc_moi = np.mean(pred_moi == y)
            feat.append(acc-acc_moi)
        result.append(float(np.mean(feat)))
    return result
