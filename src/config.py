"""Central configuration for the Brain Tumor Detection project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "brain_tumor_dataset"
MODEL_PATH = ROOT / "models" / "brain_tumor_vgg16.keras"
OUTPUT_DIR = ROOT / "outputs"

IMG_SIZE = 224
CLASS_NAMES = ["no", "yes"]   # 0 = no tumor, 1 = tumor
SEED = 42

# Split: 70% train / 15% validation / 15% test (stratified)
VAL_SIZE = 0.15
TEST_SIZE = 0.15

BATCH_SIZE = 16
EPOCHS_HEAD = 15        # phase 1: train only the new classifier head
EPOCHS_FINE = 10        # phase 2: fine-tune the last VGG16 block
LR_HEAD = 1e-3
LR_FINE = 1e-5
