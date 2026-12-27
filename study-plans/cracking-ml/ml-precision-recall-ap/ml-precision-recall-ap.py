import numpy as np

def precision_recall_ap(y_true: list, y_scores: list) -> tuple:
    y_true=np.asarray(y_true,dtype=int); y_scores=np.asarray(y_scores,dtype=np.float64); order=np.argsort(-y_scores,kind="stable"); labels=y_true[order]; scores=y_scores[order]; positives=int(np.sum(labels==1)); tp=0; fp=0; precision=[1.0]; recall=[0.0]; index=0
    while index<len(labels):
        end=index
        while end<len(labels) and scores[end]==scores[index]:
            tp+=int(labels[end]==1); fp+=int(labels[end]==0); end+=1
        precision.append(tp/(tp+fp)); recall.append(tp/positives); index=end
    average_precision=sum((recall[i]-recall[i-1])*precision[i] for i in range(1,len(recall)))
    return [round(float(v),4) for v in precision],[round(float(v),4) for v in recall],round(float(average_precision),4)
