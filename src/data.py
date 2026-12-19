"""Dataset loading and splitting."""
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

from . import config

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def load_image(path, size=config.IMG_SIZE):
    """Read an image from disk as an RGB uint8 array of shape (size, size, 3)."""
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (size, size))


def load_dataset(data_dir=config.DATA_DIR):
    """Return (images uint8 [N,H,W,3], labels int [N]) with 0=no, 1=yes."""
    images, labels = [], []
    for label, name in enumerate(config.CLASS_NAMES):
        folder = data_dir / name
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing class folder: {folder}")
        for p in sorted(folder.iterdir()):
            if p.suffix in IMAGE_EXTS:
                images.append(load_image(p))
                labels.append(label)
    return np.array(images, dtype=np.uint8), np.array(labels, dtype=np.int32)


def split_dataset(images, labels):
    """Stratified train / validation / test split."""
    x_train, x_tmp, y_train, y_tmp = train_test_split(
        images, labels,
        test_size=config.VAL_SIZE + config.TEST_SIZE,
        random_state=config.SEED, stratify=labels)
    rel_test = config.TEST_SIZE / (config.VAL_SIZE + config.TEST_SIZE)
    x_val, x_test, y_val, y_test = train_test_split(
        x_tmp, y_tmp, test_size=rel_test,
        random_state=config.SEED, stratify=y_tmp)
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)
