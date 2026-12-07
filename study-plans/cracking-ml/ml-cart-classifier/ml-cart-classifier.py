import numpy as np

def cart_classify(X_train: list, y_train: list, X_test: list, max_depth: int = 5, min_samples: int = 2) -> list:
    """
    Returns one predicted class label per test row.
    """
    X_train = np.asarray(X_train, dtype = np.float64)
    X_test = np.asarray(X_test, dtype = np.float64)
    y_train = np.asarray(y_train)

    def gini(y):
        label, counts = np.unique(y, return_counts = True)
        prob = counts/len(y)
        return 1 - np.dot(prob,prob)

    def major_class(y):
        labels, counts = np.unique(y, return_counts = True)
        return labels[np.argmax(counts)]
        
    def best_split(X,y):
        n, d = X.shape
        parent = gini(y)
        best_gain = 0.0
        best = None

        for j in range(d):
            for t in np.unique(X[:,j]):
                left = X[:,j] <= t
                n_left = left.sum()
                if n_left == 0 or n_left == n:
                    continue
                child = (n_left*gini(y[left])+(n-n_left)*gini(y[~left]))/n
                gain = parent - child

                if gain > best_gain+1e-12:
                    best_gain = gain
                    best = (j,t)
        return best

    def build(X,y,depth):
        if depth >= max_depth or len(y) < min_samples or len(np.unique(y)) == 1:
            return {"label":major_class(y)}
        split = best_split(X, y)
        if split is None:                       # không có gain dương
            return {"label": major_class(y)}

        j, t = split
        left = X[:, j] <= t
        return {
            "feature": j,
            "threshold": t,
            "left": build(X[left], y[left], depth + 1),
            "right": build(X[~left], y[~left], depth + 1),
        }

    def predict_one(node, x):
        while "label" not in node:
            if x[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return node["label"]

    tree = build(X_train, y_train, 0)
    return [predict_one(tree, x) for x in X_test]

