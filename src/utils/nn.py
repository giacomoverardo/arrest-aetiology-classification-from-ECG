import torch
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, roc_auc_score, confusion_matrix,
    f1_score, precision_recall_curve, auc
)

def bounded_output(x, lower, upper):
    # # https://stackoverflow.com/questions/62562463/constraining-a-neural-networks-output-to-be-within-an-arbitrary-range
    # scale = upper - lower
    # return scale * tf.nn.sigmoid(x) + lower
    return torch.sigmoid(x) * (upper - lower) + lower

def compute_test_results(targets, preds):
    """
    Compute various classification metrics given true labels and predicted scores.
    
    :param targets: True labels (tensor or array-like)
    :param preds: Predicted scores or probabilities (tensor or array-like)
    """    
    y_true = targets.detach().cpu().numpy() if isinstance(targets, torch.Tensor) else np.asarray(targets)
    y_scores = preds.detach().cpu().numpy() if isinstance(preds, torch.Tensor) else np.asarray(preds)
    y_pred = np.argmax(y_scores, axis=1)

    results = {}
    results['accuracy'] = accuracy_score(y_true, y_pred)

    roc_auc = np.nan
    if len(np.unique(y_true)) >= 2:
        try:
            roc_auc = roc_auc_score(y_true, y_scores[:, 1])
        except Exception:
            pass
    results['roc_auc'] = roc_auc

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    results['true_positives'] = tp
    results['true_negatives'] = tn
    results['false_positives'] = fp
    results['false_negatives'] = fn

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    results['sensitivity'] = sensitivity
    results['specificity'] = specificity

    results['f1_score'] = f1_score(y_true, y_pred)

    auprc = np.nan
    if len(np.unique(y_true)) >= 2:
        try:
            precision, recall, _ = precision_recall_curve(y_true, y_scores[:, 1])
            auprc = auc(recall, precision)
        except Exception:
            pass
    results['auprc'] = auprc

    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    plr = sensitivity / (1 - specificity) if (1 - specificity) > 0 else 0.0
    nlr = (1 - sensitivity) / specificity if specificity > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    results['npv'] = npv
    results['ppv'] = ppv
    results['plr'] = plr
    results['nlr'] = nlr

    dca_results = compute_dca(y_true, y_scores[:, 1])
    results['dca'] = dca_results
    return results

def compute_dca(y_true, y_scores, thresholds=None):
    y_true = np.asarray(y_true).astype(int)
    y_scores = np.asarray(y_scores).astype(float)
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)

    N = y_true.size
    prev = y_true.mean()
    odds = thresholds / (1 - thresholds)

    # Predictions for all thresholds in one shot: [T, N] boolean
    pred_pos = (y_scores[None, :] >= thresholds[:, None])
    TP = (pred_pos @ y_true[:, None]).ravel()
    FP = (pred_pos @ (1 - y_true)[:, None]).ravel()

    nb_model = (TP / N) - (FP / N) * odds
    nb_all = prev - (1 - prev) * odds
    nb_none = np.zeros_like(thresholds)

    return {
        'thresholds': thresholds,
        'net_benefit_model': nb_model,
        'net_benefit_treat_all': nb_all,
        'net_benefit_treat_none': nb_none,
        'prevalence': prev
    }
if __name__ == '__main__':
    pass