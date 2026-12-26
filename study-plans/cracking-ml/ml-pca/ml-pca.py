import numpy as np

def pca(X: list, n_components: int = 2) -> tuple:
    """
    Returns transformed rows and explained variance ratios.
    """
    X = np.asarray(X, dtype = np.float64)
    X_centered = X - np.mean(X, axis = 0)
    cov = (X_centered.T@X_centered)/(len(X_centered)-1)
    vals, vecs = np.linalg.eigh(cov)
    vals_rank = vals/np.sum(vals)
    idx_desc = np.argsort(vals_rank, kind = "stable")[::-1][:n_components]
    W = vecs[:, idx_desc]
    max_abs_idx = np.argmax(np.abs(W), axis=0)
    signs = np.where(W[max_abs_idx, np.arange(n_components)] < 0, -1.0, 1.0)
    W = W * signs
    Z = X_centered@W
    return (Z.tolist(),vals_rank[idx_desc].tolist())
    
