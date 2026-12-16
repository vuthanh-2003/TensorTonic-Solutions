import numpy as np

def stacking_classify(X_train: list, y_train: list, X_test: list, n_folds: int = 3, seed: int = 42) -> list:
    X_train = np.asarray(X_train, dtype=np.float64)
    X_test = np.asarray(X_test, dtype=np.float64)
    y_train = np.asarray(y_train)
    n = len(y_train)

    def gini(y):
        _, c = np.unique(y, return_counts=True)
        p = c / len(y)
        return 1.0 - np.dot(p, p)

    def majority(y):                      # nhãn phổ biến nhất, hòa -> nhỏ nhất
        labels, c = np.unique(y, return_counts=True)
        return labels[np.argmax(c)]

    # ---------- base model 1: decision stump ----------
    def fit_stump(X, y):
        N, d = X.shape
        parent = gini(y)
        best_gain, best = 0.0, None
        for j in range(d):                              # cột theo thứ tự
            for t in np.unique(X[:, j]):                # ngưỡng tăng dần
                left = X[:, j] <= t
                nl = left.sum()
                if nl == 0 or nl == N:
                    continue
                child = (nl * gini(y[left]) + (N - nl) * gini(y[~left])) / N
                gain = parent - child
                if gain > best_gain + 1e-12:            # tốt hơn HẲN, gain > 0
                    best_gain = gain
                    best = (j, t, majority(y[left]), majority(y[~left]))
        if best is None:
            return ("const", majority(y))
        return ("split",) + best

    def predict_stump(m, X):
        if m[0] == "const":
            return np.full(len(X), m[1])
        _, j, t, ll, lr = m
        return np.where(X[:, j] <= t, ll, lr)

    # ---------- base model 2: 3-NN ----------
    def predict_knn(Xtr, ytr, Xq, k=3):
        k = min(k, len(ytr))
        out = []
        for x in Xq:
            d2 = ((Xtr - x) ** 2).sum(axis=1)
            order = np.argsort(d2, kind="stable")[:k]   # hòa khoảng cách -> thứ tự dòng
            out.append(majority(ytr[order]))            # hòa phiếu -> nhãn nhỏ nhất
        return np.array(out)

    def base_features(Xtr, ytr, Xq):
        s = predict_stump(fit_stump(Xtr, ytr), Xq)
        k = predict_knn(Xtr, ytr, Xq)
        return np.column_stack([s, k]).astype(np.float64)

    # ---------- out-of-fold features ----------
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, n_folds)
    Z = np.zeros((n, 2))
    for i, val in enumerate(folds):
        tr = np.concatenate([folds[j] for j in range(n_folds) if j != i])
        Z[val] = base_features(X_train[tr], y_train[tr], X_train[val])

    # ---------- test features: refit trên toàn bộ train ----------
    Zt = base_features(X_train, y_train, X_test)

    # ---------- meta: logistic one-vs-rest ----------
    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    classes = np.unique(y_train)
    scores = np.zeros((len(X_test), len(classes)))
    for ci, c in enumerate(classes):
        t = (y_train == c).astype(np.float64)
        w = np.zeros(Z.shape[1]); b = 0.0
        for _ in range(500):
            p = sigmoid(Z @ w + b)
            g = p - t
            w -= 0.1 * (Z.T @ g) / n
            b -= 0.1 * g.mean()
        scores[:, ci] = Zt @ w + b
    return [int(classes[i]) for i in np.argmax(scores, axis=1)]   # hòa -> lớp đầu