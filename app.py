"""Streamlit demo:  streamlit run app.py"""
import re

import cv2
import numpy as np
import streamlit as st
from tensorflow import keras

from src import config

st.set_page_config(page_title="Brain MRI Screening", page_icon="🧠", layout="wide")

TEAL, AMBER = "#4db6ac", "#f2a33a"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'IBM Plex Sans', sans-serif; }}
.block-container {{ padding-top: 4.5rem !important; max-width: 1100px; }}
#MainMenu, footer {{ visibility: hidden; }}

.stApp h1.title {{ font-size: 2.6rem !important; font-weight: 600; letter-spacing: -0.02em;
    line-height: 1.15 !important; margin: 0; padding: 0 !important; }}
.stApp p.subtitle {{ color: #8b98a5; font-size: 1.05rem; margin: .5rem 0 1.6rem; max-width: 46ch; }}

/* scan viewport */
[data-testid="stImage"] img {{
    background: #000; border-radius: 4px; border: 1px solid #263140;
}}
.viewport-empty {{
    height: 360px; border: 1px dashed #2c3a4a; border-radius: 4px;
    display: flex; align-items: center; justify-content: center; text-align: center;
    color: #6f7e8c; padding: 0 2rem; line-height: 1.5;
}}

/* findings panel */
.finding {{ border-left: 4px solid var(--accent); padding: .2rem 0 .2rem 1.2rem; }}
.verdict {{ font-size: 1.5rem; font-weight: 600; color: var(--accent); }}
.prob {{ font-size: 3.2rem; font-weight: 600; line-height: 1.1; margin-top: .3rem; }}
.prob span {{ font-size: 1rem; font-weight: 400; color: #8b98a5; margin-left: .5rem; }}
.scale {{
    position: relative; height: 8px; border-radius: 4px; margin: 1.6rem 0 .4rem;
    background: linear-gradient(90deg, {TEAL} 0%, #2a3644 50%, {AMBER} 100%);
}}
.scale .tick {{ position: absolute; left: 50%; top: -5px; width: 2px; height: 18px; background: #e6edf3; }}
.scale .dot {{
    position: absolute; top: 50%; width: 18px; height: 18px; border-radius: 50%;
    transform: translate(-50%, -50%); background: var(--accent);
    border: 3px solid #0f1419; box-shadow: 0 0 0 1px var(--accent);
}}
.axis {{ display: flex; justify-content: space-between; color: #8b98a5; font-size: .82rem; }}
.note {{ color: #b3bec9; margin-top: 1.1rem; line-height: 1.5; max-width: 52ch; }}
.meta {{ color: #8b98a5; font-size: .9rem; margin-top: .6rem; }}
.disclaimer {{ color: #6f7e8c; font-size: .85rem; margin-top: 2.5rem;
    border-top: 1px solid #1f2a36; padding-top: 1rem; }}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    return keras.models.load_model(config.MODEL_PATH, safe_mode=False)


def read_uploaded(file):
    data = np.frombuffer(file.read(), np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def predict(img):
    x = cv2.resize(img, (config.IMG_SIZE, config.IMG_SIZE))[None].astype("float32")
    return float(get_model().predict(x, verbose=0)[0][0])


def sample_files():
    files = []
    for name in config.CLASS_NAMES:
        folder = config.DATA_DIR / name
        if folder.is_dir():
            files += sorted(p for p in folder.iterdir()
                            if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    return files


def test_accuracy():
    report = config.OUTPUT_DIR / "test_report.txt"
    if report.exists():
        m = re.search(r"Accuracy:\s*([0-9.]+)", report.read_text())
        if m:
            return float(m.group(1))
    return None


# ---------- header ----------
st.markdown('<h1 class="title">Brain MRI screening</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Upload a brain MRI slice and the model estimates '
            'how likely it is to show a tumor.</p>', unsafe_allow_html=True)

if not config.MODEL_PATH.exists():
    st.error("No trained model found. Run `python -m src.train` first, then reload this page.")
    st.stop()

# ---------- input ----------
left, right = st.columns([5, 6], gap="large")

img, source_note = None, ""
with left:
    mode = st.radio("Image source", ["Upload a scan", "Use a dataset sample"],
                    horizontal=True, label_visibility="collapsed")
    if mode == "Upload a scan":
        file = st.file_uploader("MRI image (JPG or PNG)", type=["jpg", "jpeg", "png"])
        if file:
            img = read_uploaded(file)
            if img is None:
                st.error("That file couldn't be read as an image. Try a JPG or PNG.")
    else:
        samples = sample_files()
        choice = st.selectbox(
            "Sample", samples,
            format_func=lambda p: f"{p.parent.name.upper()} · {p.name}",
            index=None, placeholder="Choose a scan")
        if choice is not None:
            img = cv2.cvtColor(cv2.imread(str(choice)), cv2.COLOR_BGR2RGB)
            label = "tumor" if choice.parent.name == "yes" else "no tumor"
            source_note = f"Dataset label for this scan: {label}"

    if img is not None:
        st.image(img, width="stretch")
    else:
        st.markdown('<div class="viewport-empty">Upload an MRI slice, or pick a sample '
                    'from the dataset, to see the model\'s reading.</div>',
                    unsafe_allow_html=True)

# ---------- findings ----------
with right:
    if img is not None:
        with st.spinner("Analysing scan…"):
            prob = predict(img)
        flagged = prob >= 0.5
        accent = AMBER if flagged else TEAL
        verdict = "Tumor likely present" if flagged else "No tumor detected"
        if 0.35 <= prob <= 0.65:
            note = ("The score is close to the 50% threshold, so treat this result "
                    "as uncertain.")
        elif flagged:
            note = "The model found patterns it associates with a tumor in this scan."
        else:
            note = "The model found no patterns it associates with a tumor in this scan."

        st.markdown(f"""
<div class="finding" style="--accent:{accent}">
  <div class="verdict">{verdict}</div>
  <div class="prob">{prob:.1%}<span>tumor probability</span></div>
  <div class="scale"><div class="tick"></div><div class="dot" style="left:{prob*100:.1f}%"></div></div>
  <div class="axis"><span>0% · no tumor</span><span>50% threshold</span><span>100% · tumor</span></div>
  <div class="note">{note}</div>
  {f'<div class="meta">{source_note}</div>' if source_note else ''}
</div>
""", unsafe_allow_html=True)
    else:
        st.markdown('<div class="viewport-empty" style="height:200px">'
                    'The result will appear here.</div>', unsafe_allow_html=True)

    with st.expander("About this model"):
        acc = test_accuracy()
        st.markdown(
            "- **Architecture:** VGG16 pretrained on ImageNet, with a small classifier head\n"
            "- **Training data:** 253 MRI images (98 without tumor, 155 with tumor)\n"
            "- **Input:** resized to 224 × 224 pixels\n"
            + (f"- **Accuracy on held-out test images:** {acc:.0%}\n" if acc else "")
            + "- Works best on grayscale MRI slices like those in the dataset. "
              "Colorized or watermarked images may give unreliable results."
        )

st.markdown('<div class="disclaimer">Educational project, not a medical device. '
            'Do not use it to diagnose or make health decisions.</div>',
            unsafe_allow_html=True)