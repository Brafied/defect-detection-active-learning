import torch
from sklearn.metrics import roc_curve, auc

def evaluate_model(model, testing_loader):
    device = next(model.parameters()).device
    
    y_true = []
    y_score = []
    model.eval()
    with torch.no_grad():
        for pixel_values, label, _ in testing_loader:
            pixel_values = pixel_values.to(device)

            logits = model(pixel_values)
            probabilities = torch.sigmoid(logits)

            y_true.extend(label.tolist())
            y_score.extend(probabilities.cpu().tolist())

    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    return {
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds,
        "roc_auc": roc_auc
    }