import numpy as np

def adaboost_classify(X_train: list, y_train: list, X_test: list, n_estimators: int = 10, seed: int = 42) -> list:
    """
    Returns one boosted label per test row.
    """
    X_train = np.asarray(X_train, dtype = np.float64)
    X_test = np.asarray(X_test, dtype = np.float64)
    y_train = np.asarray(y_train)
    n,d = X_train.shape
    w = np.full(n,1/n)
    l_stump = []
    predict = []
    l_alpha = []
    for estimator in range(n_estimators):
        best_eps = np.inf
        for j in range(d):
            for t in np.unique(X_train[:,j]):
                for p in [1,-1]:
                    pred = np.where(X_train[:,j] <= t, -p, p)
                    eps = np.sum(w[pred != y_train])
                    if eps < best_eps:
                        best_eps = eps
                        best_j = j
                        best_t = t
                        best_p = p
                        best_pred = pred
        l_stump.append((best_j,best_t,best_p))
        predict.append(best_pred)
        best_eps = np.clip(best_eps,1e-12, 1-1e-12)
        alpha = (1/2)*np.log((1-best_eps)/best_eps)
        l_alpha.append(alpha)
        w = w*np.exp(-alpha*y_train*best_pred)
        w = w/np.sum(w)
    H = []
    arr = np.zeros(X_test.shape[0])
    for (pred_j,pred_t,pred_p),alp in zip(l_stump,l_alpha):
        score = np.where(X_test[:, pred_j] <= pred_t, -pred_p, pred_p)
        arr += alp*score

    H = np.where(arr >= 0, 1, -1)
    return H.tolist()
    
    
            
                    
    
