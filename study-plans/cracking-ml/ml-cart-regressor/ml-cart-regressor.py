import numpy as np

def cart_regress(X_train: list, y_train: list, X_test: list, max_depth: int = 5, min_samples: int = 2) -> list:
    """
    Returns one regression prediction per test row.
    """
    X_train = np.asarray(X_train, dtype = np.float64)
    y_train = np.asarray(y_train, dtype = np.float64)
    X_test = np.asarray(X_test, dtype = np.float64)

    def mse(y):
        y_mean = np.mean(y)
        return (np.dot(y-y_mean, y-y_mean))/len(y)

    def best_split(X,y):
        n,d = X.shape
        parent = mse(y)
        max_var_reduce = 0.0
        best = None
        for j in range(d):
            for t in np.unique(X[:,j]):
                left = X[:,j] <= t
                n_left = left.sum()
                if n_left == 0 or n_left ==n:
                    continue
                child = (n_left*mse(y[left]) + (n-n_left)*mse(y[~left]))/n
                var_reduce = parent - child

                if var_reduce > max_var_reduce + 1e-12:
                    max_var_reduce = var_reduce
                    best = (j,t)
        return best

    def build(X,y,depth):
        if depth >= max_depth or len(y) < min_samples or len(np.unique(y)) == 1:
            return {'label': np.mean(y)}

        split = best_split(X,y)
        if split is None:
            return {"label": np.mean(y)}

        j,t = split
        left = X[:,j] <= t
        return {
            "feature":j,
            "threshold": t,
            "left": build(X[left], y[left], depth +1),
            "right": build(X[~left], y[~left], depth + 1)
        }

    def predict(node,x):
        while "label" not in node:
            if x[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return node["label"]

    tree = build(X_train,y_train,0)
    return [predict(tree,x) for x in X_test]
        
