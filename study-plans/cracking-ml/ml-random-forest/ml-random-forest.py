import numpy as np

def random_forest_classify(X_train: list, y_train: list, X_test: list, n_estimators: int = 10, max_depth: int = 5, max_features = "sqrt", seed: int = 42) -> list:
    """
    Returns one random-forest prediction per test row.
    """
    X_train = np.asarray(X_train, dtype = np.float64)
    X_test = np.asarray(X_test, dtype = np.float64)
    y_train = np.asarray(y_train)
    n, d = X_train.shape

    if max_features == 'sqrt':
        m = max(1,int(np.floor(np.sqrt(d))))
    elif max_features == 'log2':
        m = max(1,int(np.floor(np.log2(d))))
    else:
        m = int(max_features)
    m = min(d,m)

    def gini(y):
        _, c = np.unique(y, return_counts = True)
        p = c/len(y)
        return 1 - np.dot(p,p)

    def major(y):
        labels, c = np.unique(y, return_counts = True)
        return int(labels[np.argmax(c)])

    def best_split(X, y, feats):
        N = len(y)
        parent = gini(y)
        best_gain = 0.0
        best = None
        for j in feats:
            for t in np.unique(X[:,j]):
                left = X[:,j] <= t
                nl = left.sum()
                if nl == 0 or nl == N:
                    continue
                child = (nl*gini(y[left]) + (N-nl)*gini(y[~left]))/N
                gain = parent - child
                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best = (j,t)
        return best

    def build(X, y, depth, rng):
        if depth >= max_depth or len(y) < 2 or len(np.unique(y)) == 1:
            return {"label": major(y)}
        feats = np.sort(rng.choice(d, size = m, replace = False))
        s = best_split(X,y,feats)
        if s is None:
            return {"label": major(y)}
        j,t = s
        L = X[:,j] <= t
        return {"f":j, "t":t,
                "l": build(X[L], y[L], depth + 1, rng),
                "r": build(X[~L], y[~L], depth + 1, rng)
               }

    def predict_one(node,x):
        while "label" not in node:
            node = node["l"] if x[node["f"]] <= node["t"] else node["r"]
        return node["label"]

    trees = []
    rng = np.random.RandomState(seed)
    for i in range(n_estimators):
        idx = rng.randint(0,n, size = n)
        trees.append(build(X_train[idx], y_train[idx], 0, rng))

    out = []
    for x in X_test:
        votes = [predict_one(tr, x) for tr in trees]
        labels, c = np.unique(votes, return_counts = True)
        out.append(int(labels[np.argmax(c)]))
    return out
