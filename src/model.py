"""VGG16 transfer-learning model."""
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input

from . import config


def build_model():
    """VGG16 (ImageNet) backbone + small classifier head.

    Augmentation and VGG16 preprocessing live inside the model, so saved
    models accept raw RGB images in the 0-255 range.
    """
    inputs = keras.Input(shape=(config.IMG_SIZE, config.IMG_SIZE, 3))
    x = layers.RandomFlip("horizontal")(inputs)       # active only in training
    x = layers.RandomRotation(0.06)(x)
    x = layers.RandomZoom(0.1)(x)
    x = layers.Lambda(preprocess_input, name="vgg_preprocess")(x)

    base = VGG16(weights="imagenet", include_top=False,
                 input_shape=(config.IMG_SIZE, config.IMG_SIZE, 3))
    base.trainable = False
    x = base(x, training=False)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)   # P(tumor)
    return keras.Model(inputs, outputs, name="brain_tumor_vgg16")


def compile_model(model, lr):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")])


def unfreeze_last_block(model):
    """Unfreeze VGG16's last conv block (block5) for fine-tuning."""
    base = model.get_layer("vgg16")
    base.trainable = True
    for layer in base.layers:
        layer.trainable = layer.name.startswith("block5")
