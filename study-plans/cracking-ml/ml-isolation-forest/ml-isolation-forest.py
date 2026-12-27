import numpy as np

def isolation_forest(X: list, n_estimators: int = 100, max_samples: int = 256, seed: int = 42) -> list:
    """
    Returns one anomaly score per input row.
    """
    X = np.asarray(X,dtype = np.float64)
    rng = np.random.RandomState(seed)
    n, d = X.shape
    sample_size = min(max_samples, n)
    def c(n_samples):
        if n_samples <= 1:
            return 0.0
        if n_samples == 2:
            return 1.0
        return 2.0*(np.log(n_samples-1) + 0.5772156649) - 2*(n_samples-1)/n_samples

    def build_tree(X, depth, rng):
        n_sample = len(X)
        if depth >= np.ceil(np.log2(sample_size)) or n_sample <= 1:
            return {"size": n_sample}
        lo, hi = X.min(axis = 0), X.max(axis = 0)
        candidates = np.flatnonzero(hi>lo)
        if len(candidates) == 0:
            return {"size": n_sample}
        q = candidates[rng.randint(len(candidates))]
        p = rng.uniform(lo[q], hi[q])
        left = X[:, q] <p
        return {"q": q, "p": p,
               "left": build_tree(X[left], depth+1, rng),
               "right": build_tree(X[~left], depth+1, rng)}

    def path_length(x, node, depth = 0):
        if "size" in node:
            return depth + c(node["size"])
        child = "left" if x[node["q"]] < node["p"] else "right"
        return path_length(x, node[child], depth + 1)
    
    total = np.zeros(n)
    for _ in range(n_estimators):
        sample = rng.choice(n,sample_size, replace = False)
        tree = build_tree(X[sample], 0, rng)
        for index,x in enumerate(X):
            total[index] += path_length(x,tree)

    mean_h = total/n_estimators
    return 2**(-mean_h/c(sample_size))
            
        
    
