"""Evaluate on the held-out test set:  python -m src.evaluate"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve)
from tensorflow import keras

from . import config
from .data import load_dataset, split_dataset


def main():
    model = keras.models.load_model(config.MODEL_PATH, safe_mode=False)
    images, labels = load_dataset()
    _, _, (x_test, y_test) = split_dataset(images, labels)

    probs = model.predict(x_test, verbose=0).ravel()
    preds = (probs >= 0.5).astype(int)

    report = classification_report(y_test, preds, target_names=config.CLASS_NAMES)
    cm = confusion_matrix(y_test, preds)
    auc = roc_auc_score(y_test, probs)
    acc = (preds == y_test).mean()
    text = f"Test images: {len(y_test)}\nAccuracy: {acc:.4f}\nROC-AUC: {auc:.4f}\n\n{report}\n{cm}\n"
    print(text)
    (config.OUTPUT_DIR / "test_report.txt").write_text(text)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=config.CLASS_NAMES, yticklabels=config.CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion matrix")
    fig.tight_layout(); fig.savefig(config.OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_test, probs)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}"); ax.plot([0, 1], [0, 1], "--", c="gray")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve"); ax.legend()
    fig.tight_layout(); fig.savefig(config.OUTPUT_DIR / "roc_curve.png", dpi=150)
    plt.close(fig)
    print(f"Saved plots to {config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
