import numpy as np

def agglomerative(X: list, n_clusters: int = 2, linkage: str = "single") -> list:
    X=np.asarray(X,dtype=np.float64); clusters={i:[i] for i in range(len(X))}
    def distance(left,right):
        values=np.sqrt(np.sum((X[left][:,None,:]-X[right][None,:,:])**2,axis=2))
        if linkage=="single": return float(np.min(values))
        if linkage=="complete": return float(np.max(values))
        return float(np.mean(values))
    while len(clusters)>n_clusters:
        keys=sorted(clusters); best=None
        for a_pos in range(len(keys)):
            for b_pos in range(a_pos+1,len(keys)):
                a,b=keys[a_pos],keys[b_pos]; candidate=(distance(clusters[a],clusters[b]),a,b)
                if best is None or candidate<best: best=candidate
        _,a,b=best; clusters[a]=sorted(clusters[a]+clusters[b]); del clusters[b]
    labels=np.empty(len(X),dtype=int)
    for label,key in enumerate(sorted(clusters)):
        labels[clusters[key]]=label
    return labels.tolist()