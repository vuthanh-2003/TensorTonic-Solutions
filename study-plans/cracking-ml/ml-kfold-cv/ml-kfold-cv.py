import numpy as np

def kfold_cv(X: list, y: list, model_fn, k: int = 5, seed: int = 42) -> tuple:
    X=np.asarray(X,dtype=np.float64); y=np.asarray(y); rng=np.random.RandomState(seed); indices=np.arange(len(X)); rng.shuffle(indices); folds=np.array_split(indices,k); accuracies=[]
    for fold_index in range(k):
        validation=folds[fold_index]; training=np.concatenate([folds[j] for j in range(k) if j!=fold_index]); predict=model_fn(X[training],y[training]); predictions=np.asarray(predict(X[validation])); accuracies.append(round(float(np.mean(predictions==y[validation])),4))
    return accuracies,round(float(np.mean(accuracies)),4)