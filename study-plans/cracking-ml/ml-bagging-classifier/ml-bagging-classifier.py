import numpy as np

def bagging_classify(X_train: list, y_train: list, X_test: list, n_estimators: int = 10, max_depth: int = 5, seed: int = 42) -> list:
    """
    Returns one bagged class prediction per test row.
    """
    X_train = np.asarray(X_train, dtype = np.float64)
    y_train = np.asarray(y_train)
    X_test = np.asarray(X_test, dtype = np.float64)
    result = []

    def gini(y):
        _, counts = np.unique(y, return_counts = True)
        prob = counts/len(y)
        return 1 - np.dot(prob,prob)

    def best_split(X,y):
        n,d = X.shape
        parent = gini(y)
        best_gain = 0.0
        best = None
        for j in range(d):
            for t in np.unique(X[:,j]):
                left = X[:,j] <=t
                n_left = left.sum()
                if n_left ==  0 or n_left == n:
                    continue
                child = (n_left*gini(y[left]) + (n-n_left)*gini(y[~left]))/n
                gain = parent - child

                if gain > best_gain+1e-12:
                    best_gain = gain
                    best = (j,t)
        return best
    def major_class(y):
        labels, counts = np.unique(y, return_counts = True)
        return int(labels[np.argmax(counts)])

    def build(X,y,depth):
        if depth >= max_depth or len(np.unique(y)) == 1:
            return {"label": major_class(y)}
        split = best_split(X,y)
        if split is None:
            return {"label": major_class(y)}
        j,t = split
        left = X[:,j] <= t
        return {
            "feature": j,
            "threshold": t,
            "left": build(X[left], y[left], depth+1),
            "right": build(X[~left], y[~left], depth+1)
        }
    def predict_one(node,x):
        while "label" not in node:
            if x[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return node["label"]

    trees = []
    rng = np.random.RandomState(seed)
    for i in range(n_estimators):
        index =rng.randint(0,X_train.shape[0],size = X_train.shape[0])
        trees.append(build(X_train[index],y_train[index],0))

    for x in X_test:
        vote = [predict_one(tree,x) for tree in trees]
        pred =major_class(vote)
        result.append(pred)
    return result
        
        
