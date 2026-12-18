import numpy as np

def kmeans(X: list, k: int, max_iters: int = 100, seed: int = 42) -> tuple:
    """
    Returns cluster labels and the final centroid matrix.
    """
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    rng = np.random.RandomState(seed)
    idx = rng.choice(n, k, replace=False)
    centroid = X[idx].copy()                      # (k, d)

    def assign(c):
        # (n, 1, d) - (1, k, d) -> (n, k, d) -> tổng theo d -> (n, k)
        dist = np.sum((X[:, None, :] - c[None, :, :]) ** 2, axis=2)
        return np.argmin(dist, axis=1)            # hòa thì lấy chỉ số nhỏ nhất

    for _ in range(max_iters):
        labels = assign(centroid)

        new_centroid = centroid.copy()            # cụm rỗng giữ nguyên
        for j in range(k):
            mask = labels == j
            if np.any(mask):
                new_centroid[j] = X[mask].mean(axis=0)

        converged = np.allclose(centroid, new_centroid)
        centroid = new_centroid
        if converged:
            break

    labels = assign(centroid)                     # tính lại nhãn một lần từ centroid cuối
    return labels.tolist(), centroid.tolist()