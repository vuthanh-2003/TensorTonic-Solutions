import numpy as np

def kmeans_plusplus(X: list, k: int, seed: int = 42) -> list:
    """
    Returns the selected centroid rows in selection order.
    """
    X = np.asarray(X, dtype = np.float64)
    n,d = X.shape
    rng = np.random.RandomState(seed)
    idx = rng.randint(n)
    centroid = X[idx].copy().reshape(1,-1)

    def assign(c):
        dist = np.sum((X[:, None, :]-c[None, :, :])**2, axis = 2)
        dist_min  = np.min(dist, axis = 1)
        p = dist_min/np.sum(dist_min)
        return p

    for _ in range(1,k):
        P = assign(centroid)
        idx= rng.choice(n, p = P)
        centroid = np.vstack((centroid,X[idx]))

    return centroid.tolist()
        
        
        

    
    
