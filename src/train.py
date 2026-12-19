"""Train the model:  python -m src.train"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras

from . import config
from .data import load_dataset, split_dataset
from .model import build_model, compile_model, unfreeze_last_block


def _callbacks():
    return [
        keras.callbacks.ModelCheckpoint(str(config.MODEL_PATH), monitor="val_loss",
                                        save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
    ]


def _plot(history, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for key, a, title in (("loss", ax[0], "Loss"), ("accuracy", ax[1], "Accuracy")):
        a.plot(history[key], label="train")
        a.plot(history["val_" + key], label="validation")
        a.set_title(title); a.set_xlabel("Epoch"); a.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    tf.keras.utils.set_random_seed(config.SEED)
    config.MODEL_PATH.parent.mkdir(exist_ok=True)
    config.OUTPUT_DIR.mkdir(exist_ok=True)

    images, labels = load_dataset()
    print(f"Loaded {len(images)} images | no={np.sum(labels == 0)} yes={np.sum(labels == 1)}")
    (x_tr, y_tr), (x_val, y_val), _ = split_dataset(images, labels)
    print(f"train={len(x_tr)} val={len(x_val)}")

    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_tr)
    class_weight = {0: weights[0], 1: weights[1]}

    model = build_model()

    print("\n== Phase 1: training classifier head ==")
    compile_model(model, config.LR_HEAD)
    h1 = model.fit(x_tr, y_tr, validation_data=(x_val, y_val),
                   epochs=config.EPOCHS_HEAD, batch_size=config.BATCH_SIZE,
                   class_weight=class_weight, callbacks=_callbacks())

    print("\n== Phase 2: fine-tuning VGG16 block5 ==")
    unfreeze_last_block(model)
    compile_model(model, config.LR_FINE)
    h2 = model.fit(x_tr, y_tr, validation_data=(x_val, y_val),
                   epochs=config.EPOCHS_FINE, batch_size=config.BATCH_SIZE,
                   class_weight=class_weight, callbacks=_callbacks())

    history = {k: h1.history[k] + h2.history[k] for k in h1.history}
    _plot(history, config.OUTPUT_DIR / "training_curves.png")
    (config.OUTPUT_DIR / "history.json").write_text(json.dumps(history, indent=2))
    model.save(config.MODEL_PATH)
    print(f"\nModel saved to {config.MODEL_PATH}")
    print("Next: python -m src.evaluate")


if __name__ == "__main__":
    main()
