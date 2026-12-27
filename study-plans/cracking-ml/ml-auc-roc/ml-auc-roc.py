import numpy as np

def auc_roc(y_true: list, y_scores: list) -> tuple:
    y_true=np.asarray(y_true,dtype=int); y_scores=np.asarray(y_scores,dtype=np.float64); order=np.argsort(-y_scores,kind="stable"); labels=y_true[order]; scores=y_scores[order]; positives=int(np.sum(labels==1)); negatives=int(np.sum(labels==0)); tp=0; fp=0; fpr=[0.0]; tpr=[0.0]; index=0
    while index<len(labels):
        end=index
        while end<len(labels) and scores[end]==scores[index]:
            tp+=int(labels[end]==1); fp+=int(labels[end]==0); end+=1
        fpr.append(fp/negatives); tpr.append(tp/positives); index=end
    area=sum((fpr[i]-fpr[i-1])*(tpr[i]+tpr[i-1])/2.0 for i in range(1,len(fpr)))
    return [round(float(v),4) for v in fpr],[round(float(v),4) for v in tpr],round(float(area),4)