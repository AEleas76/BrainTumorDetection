"""Predict on a single image:  python -m src.predict path/to/mri.jpg"""
import sys

import numpy as np
from tensorflow import keras

from . import config
from .data import load_image


def predict_image(model, path):
    """Return (label, probability_of_tumor)."""
    img = load_image(path)[None, ...].astype("float32")
    prob = float(model.predict(img, verbose=0)[0][0])
    return ("yes" if prob >= 0.5 else "no"), prob


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m src.predict <image_path>")
    model = keras.models.load_model(config.MODEL_PATH, safe_mode=False)
    label, prob = predict_image(model, sys.argv[1])
    verdict = "Tumor detected" if label == "yes" else "No tumor detected"
    print(f"{verdict} (P(tumor) = {prob:.3f})")


if __name__ == "__main__":
    main()
