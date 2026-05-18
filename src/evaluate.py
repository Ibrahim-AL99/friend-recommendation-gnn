"""
evaluate.py
-----------
Threshold tuning, evaluation metrics, and plotting utilities.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, roc_auc_score, roc_curve,
)


def tune_threshold(y_true, probs, thresholds=np.linspace(0.1, 0.9, 17)):
    """Return the threshold in [0.1, 0.9] that maximises F1 on the validation set."""
    best_t, best_f1 = 0.5, 0.0
    for t in thresholds:
        f1 = f1_score(y_true, (probs >= t).astype(int))
        if f1 > best_f1:
            best_f1, best_t = f1, t
    print(f"  Best threshold (Val): {best_t:.2f}  |  Val-F1: {best_f1:.4f}")
    return best_t


def evaluate(name, y_true, probs, threshold):
    """Evaluate a model on the test set using a pre-tuned threshold."""
    preds = (probs >= threshold).astype(int)
    acc   = accuracy_score(y_true, preds)
    auc   = roc_auc_score(y_true, probs)
    f1    = f1_score(y_true, preds)
    print(f"\n{'='*52}")
    print(f"  {name}")
    print(f"  Threshold: {threshold:.2f} | Accuracy: {acc:.4f} | AUC: {auc:.4f} | F1: {f1:.4f}")
    print(classification_report(y_true, preds, digits=4))
    return {"acc": acc, "auc": auc, "f1": f1, "preds": preds, "probs": probs}


def plot_learning_curve(history: dict, title: str = "Learning Curve"):
    plt.figure(figsize=(8, 4))
    plt.plot(history["train"], label="Train Loss", lw=2)
    plt.plot(history["val"],   label="Val Loss",   lw=2, linestyle="--")
    plt.axvline(np.argmin(history["val"]), color="red", linestyle=":", label="Best Val Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_roc_curves(results: list, y_test):
    """results: list of (name, probs, res_dict)"""
    fig, axes = plt.subplots(1, len(results), figsize=(7 * len(results), 5))
    if len(results) == 1:
        axes = [axes]
    for ax, (name, probs, res) in zip(axes, results):
        fpr, tpr, _ = roc_curve(y_test, probs)
        ax.plot(fpr, tpr, lw=2, label=f'AUC = {res["auc"]:.3f}')
        ax.plot([0, 1], [0, 1], "--", color="gray", label="Random baseline")
        ax.set_title(f"ROC Curve — {name}", fontsize=13)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_confusion_matrices(results: list, y_test):
    """results: list of (name, res_dict)"""
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5))
    if len(results) == 1:
        axes = [axes]
    for ax, (name, res) in zip(axes, results):
        cm = confusion_matrix(y_test, res["preds"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Pred 0", "Pred 1"],
                    yticklabels=["True 0", "True 1"])
        ax.set_title(f"Confusion Matrix — {name}\nAcc={res['acc']:.4f} | F1={res['f1']:.4f}")
    plt.tight_layout()
    plt.show()
