import numpy as np

def gbr_predict(X_train: list, y_train: list, X_test: list, n_estimators: int = 10, max_depth: int = 3, learning_rate: float = 0.1, seed: int = 42) -> list:
    """
    Returns one boosted regression prediction per test row.
    """
    X_train = np.asarray(X_train, dtype = np.float64)
    X_test = np.asarray(X_test, dtype = np.float64)
    y_train = np.asarray(y_train, dtype = np.float64)

    F0 = np.mean(y_train)
    pred = np.full(len(y_train), F0)

    def mse(y):
        return np.mean((y-np.mean(y))**2)

    def best_split(X, r):
        N = len(r)
        parent = mse(r)
        best_gain = 0
        best = None
        for j in range(X.shape[1]):
            for t in np.unique(X[:,j]):
                left = X[:,j] <= t
                nl = left.sum()
                if nl == 0 or nl == N:
                    continue
                child = (nl*mse(r[left]) + (N-nl)*mse(r[~left]))/N
                gain = parent - child
                if gain > best_gain + 1e-12:
                    best_gain, best = gain, (j,t)
        return best
        

    def build(X, r, depth):
        if depth == max_depth or len(r) < 2 or len(np.unique(r)) == 1:
            return np.mean(r)
        s = best_split(X,r)
        if s is None:
            return np.mean(r)
        j, t = s
        L = X[:,j] <= t
        return {"feature": j, "threshold":t,
               "left": build(X[L], r[L], depth + 1),
               "right": build(X[~L], r[~L], depth + 1)}

    trees = []
    def predict_row(node,x):
        while type(node) is dict:
            node = node["left"] if x[node["feature"]]<= node["threshold"] else node["right"]
        return node

    for est in range(n_estimators):
        r = y_train - pred
        tree = build(X_train, r, 0)
        trees.append(tree)
        update = np.array([
        predict_row(tree, x)
        for x in X_train
        ])

        pred += learning_rate * update

    pred_test = np.full(len(X_test), F0, dtype=float)

    for tree in trees:
        update = np.array([
            predict_row(tree, x)
            for x in X_test
        ])

        pred_test += learning_rate * update

    return pred_test.tolist()
