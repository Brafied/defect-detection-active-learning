"""Data, training, and sampling functions shared by the four notebooks."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, ResNet50_Weights, resnet18, resnet50


def load_data(product=None, validation_fraction=0.2, seed=42, data_dir="visa_data"):
    rows = pd.read_csv(Path(data_dir) / "2cls_highshot.csv")
    if product is not None:
        rows = rows.loc[rows.object == product].reset_index(drop=True)
    strata = rows.object + "_" + rows.label
    rows["label"] = rows.label.map({"normal": 0, "anomaly": 1})
    train = rows.index[rows.split == "train"].to_numpy()
    test = rows.index[rows.split == "test"].to_numpy()
    validation = np.array([], dtype=int)
    if validation_fraction:
        labels = rows.label if product is not None else strata
        train, validation = train_test_split(
            train, test_size=validation_fraction, stratify=labels.loc[train], random_state=seed,
        )
    return rows, train, validation, test


class Images(Dataset):
    def __init__(self, rows, transform, data_dir):
        self.paths = [Path(data_dir) / name for name in rows.image]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def pretrained(architecture):
    if architecture == "resnet18":
        return resnet18(weights=ResNet18_Weights.DEFAULT), ResNet18_Weights.DEFAULT
    return resnet50(weights=ResNet50_Weights.IMAGENET1K_V2), ResNet50_Weights.IMAGENET1K_V2


@torch.no_grad()
def extract_features(rows, architecture="resnet50", train_block=False, device="cuda", data_dir="visa_data", transform=None):
    """Compute the frozen encoder once; keep its features in CPU memory."""
    network, weights = pretrained(architecture)
    layers = list(network.children())[:-3] if train_block else list(network.children())[:-1]
    encoder = nn.Sequential(*layers).to(device).eval()
    loader = DataLoader(Images(rows, transform or weights.transforms(), data_dir), batch_size=32)
    features = []
    for images in loader:
        values = encoder(images.to(device)).cpu()
        features.append(values if train_block else values.flatten(1))
    return torch.cat(features)


class Classifier(nn.Module):
    def __init__(self, architecture="resnet50", train_block=False, dropout=0.0, seed=42):
        super().__init__()
        torch.manual_seed(seed)
        network, _ = pretrained(architecture)
        self.block = network.layer4 if train_block else nn.Identity()
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten()) if train_block else nn.Identity()
        if architecture == "resnet50" and not train_block:
            torch.manual_seed(seed)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(network.fc.in_features, 1)

    def embed(self, features):
        return self.pool(self.block(features))

    def forward(self, features):
        return self.head(self.dropout(self.embed(features))).squeeze(1)


@torch.no_grad()
def predict(model, features, ids, batch_size=64):
    model.eval()
    device = next(model.parameters()).device
    return np.concatenate([
        model(features[ids[start:start + batch_size]].to(device)).sigmoid().cpu().numpy()
        for start in range(0, len(ids), batch_size)
    ])


def fit(model, features, labels, train_ids, validation_ids=(), epochs=10, head_lr=1e-3,
        block_lr=1e-4, weighted=False, seed=42, checkpoints=(), select_best=True):
    """Freeze batch-normalization statistics; select epochs using validation AP."""
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW([
        {"params": model.block.parameters(), "lr": block_lr},
        {"params": model.head.parameters(), "lr": head_lr},
    ], weight_decay=1e-4)
    target = np.asarray(labels)
    ratio = (target[train_ids] == 0).sum() / max(1, (target[train_ids] == 1).sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(ratio if weighted else 1.0, device=device))
    generator = torch.Generator().manual_seed(seed)
    history, saved, best_ap, best_state = [], {}, -1, None
    for epoch in range(1, epochs + 1):
        model.eval()
        model.dropout.train()
        order = np.asarray(train_ids)[torch.randperm(len(train_ids), generator=generator).numpy()]
        total_loss = 0.0
        for start in range(0, len(order), 16):
            ids = order[start:start + 16]
            optimizer.zero_grad()
            y = torch.tensor(target[ids], dtype=torch.float32, device=device)
            loss = loss_fn(model(features[ids].to(device)), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(ids)
        row = {"epoch": epoch, "train_loss": total_loss / len(train_ids)}
        if len(validation_ids):
            row["validation_ap"] = average_precision_score(target[validation_ids], predict(model, features, validation_ids))
            if select_best and row["validation_ap"] > best_ap:
                best_ap, best_state = row["validation_ap"], deepcopy(model.state_dict())
        if epoch in checkpoints:
            saved[epoch] = deepcopy(model.state_dict())
        history.append(row)
    if best_state is not None:
        model.load_state_dict(best_state)
    return pd.DataFrame(history), saved


def recall_threshold(labels, scores, recall=0.9):
    defects = np.sort(scores[np.asarray(labels) == 1])[::-1]
    return float(defects[int(np.ceil(recall * len(defects))) - 1])


def metrics(labels, scores, threshold=0.5):
    tn, fp, fn, tp = confusion_matrix(labels, scores >= threshold, labels=[0, 1]).ravel()
    return {
        "average_precision": average_precision_score(labels, scores),
        "roc_auc": roc_auc_score(labels, scores), "accuracy": (tn + tp) / (tn + fp + fn + tp),
        "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn), "missed_defects": fn, "false_alarms": fp,
        "detected_defects": tp, "true_negatives": tn,
    }


def prediction_table(rows, ids, scores, threshold):
    return rows.loc[ids, ["image", "object", "label"]].assign(
        score=np.asarray(scores), prediction=(np.asarray(scores) >= threshold).astype(int)).reset_index(drop=True)


def diagnostic_plots(predictions):
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    ConfusionMatrixDisplay.from_predictions(predictions.label, predictions.prediction,
        labels=[0, 1], display_labels=["Normal", "Defective"], ax=axes[0], colorbar=False)
    PrecisionRecallDisplay.from_predictions(predictions.label, predictions.score, ax=axes[1])
    RocCurveDisplay.from_predictions(predictions.label, predictions.score, ax=axes[2])
    for ax, title in zip(axes, ["Confusion matrix", "Precision–recall", "ROC"]):
        ax.set_title(title)
    fig.tight_layout()
    plt.show()


def show_errors(predictions, count=3, data_dir="visa_data"):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, count, figsize=(3 * count, 6), squeeze=False)
    for row, (label, title) in enumerate([(1, "Missed defect"), (0, "False alarm")]):
        mistakes = predictions.loc[(predictions.label == label) & (predictions.prediction != label)]
        for ax in axes[row]:
            ax.axis("off")
        for ax, example in zip(axes[row], mistakes.head(count).itertuples()):
            with Image.open(Path(data_dir) / example.image) as image:
                ax.imshow(image)
            ax.set_title(f"{title}: {example.score:.3f}")
    fig.tight_layout()
    plt.show()
