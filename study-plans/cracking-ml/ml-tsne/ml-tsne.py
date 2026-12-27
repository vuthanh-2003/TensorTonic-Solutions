import numpy as np

def tsne_affinity(X: list, perplexity: float = 5.0, tol: float = 1e-5, max_binary_search: int = 50) -> list:
    X=np.asarray(X,dtype=np.float64); n=len(X); distances=np.sum((X[:,None,:]-X[None,:,:])**2,axis=2); conditional=np.zeros((n,n),dtype=np.float64); target=np.log(perplexity)
    for i in range(n):
        mask=np.arange(n)!=i; row_distances=distances[i,mask]; beta=1.0; lower=-np.inf; upper=np.inf
        for _ in range(max_binary_search):
            values=np.exp(-(row_distances-np.min(row_distances))*beta); probabilities=values/np.sum(values); entropy=-np.sum(probabilities*np.log(np.maximum(probabilities,1e-300))); difference=entropy-target
            if abs(difference)<=tol: break
            if difference>0:
                lower=beta; beta=beta*2.0 if np.isinf(upper) else (beta+upper)/2.0
            else:
                upper=beta; beta=beta/2.0 if np.isinf(lower) else (beta+lower)/2.0
        values=np.exp(-(row_distances-np.min(row_distances))*beta); conditional[i,mask]=values/np.sum(values)
    affinity=(conditional+conditional.T)/(2.0*n)
    return [[round(float(value),4) for value in row] for row in affinity]
