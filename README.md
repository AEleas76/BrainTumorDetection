# Brain Tumor Detection (MRI) — VGG16 Transfer Learning

Binary classifier that predicts whether a brain MRI image contains a tumor
(`yes`) or not (`no`), using a pretrained VGG16 backbone.

> **Disclaimer:** educational project only. It is not a medical device and must
> not be used for diagnosis.

## Project structure

```
brain-tumor-detection/
├── data/brain_tumor_dataset/   # 253 MRI images: no/ (98), yes/ (155)
├── src/
│   ├── config.py               # paths & hyperparameters
│   ├── data.py                 # loading + stratified train/val/test split
│   ├── model.py                # VGG16 model
│   ├── train.py                # two-phase training
│   ├── evaluate.py             # test metrics, confusion matrix, ROC
│   └── predict.py              # single-image prediction (CLI)
├── app.py                      # Streamlit web demo
├── notebooks/                  # your original notebook and script
├── models/                     # trained model is saved here
├── outputs/                    # plots and reports are saved here
└── requirements.txt
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Run everything from the project root.

```bash
python -m src.train              # trains and saves models/brain_tumor_vgg16.keras
python -m src.evaluate           # writes outputs/test_report.txt, confusion_matrix.png, roc_curve.png
python -m src.predict "data/brain_tumor_dataset/yes/Y1.jpg"
streamlit run app.py             # web demo
```

The first training run downloads the VGG16 ImageNet weights (~58 MB), so an
internet connection is needed once. A CPU is enough for this small dataset.

## Improvements over the original script

| Original | This version |
|---|---|
| Hard-coded `./Desktop/DataFlair/...` path | Relative paths via `config.py` |
| Test set also used as validation (data leakage) | Separate 70/15/15 train/val/test split |
| `fit_generator` (removed in modern TensorFlow) | `model.fit` |
| Images fed to VGG16 as BGR / 255 | RGB + proper `vgg16.preprocess_input` |
| 2-unit softmax + binary crossentropy | 1-unit sigmoid + binary crossentropy |
| Frozen backbone only | Head training, then fine-tuning of block5 |
| No class balancing | Class weights, early stopping, LR scheduling |
| No saved model | Model saved; predict CLI and Streamlit app |
| Accuracy only | Precision/recall/F1, confusion matrix, ROC-AUC |


## Dataset and Project Scope

This project uses a small brain MRI image dataset obtained from Kaggle (253 images: 155 tumor-positive and 98 tumor-negative images).

The objective is to demonstrate an end-to-end deep learning workflow using VGG16 transfer learning, including image preprocessing, model training, fine-tuning, evaluation and deployment through a Streamlit interface.

The dataset size and scope are intentionally limited for educational and portfolio purposes. The model has not been clinically validated and is not intended for medical diagnosis or real-world clinical decision-making.
## Notes

- The dataset is small (253 images), so the test set is only ~38 images and
  results will vary between runs. Treat metrics as indicative.
- Image sizes vary widely; everything is resized to 224×224.
