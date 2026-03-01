import os
import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras

# App Config

st.set_page_config(
    page_title="Flower Recognition (Oxford 102)",
    page_icon="🌸",
    layout="centered"
)

st.title("🌸 Flower Recognition (Oxford Flowers 102)")
st.markdown(
    "<p style='color:gray;'>Upload a flower image and get the Top-5 predicted classes.</p>",
    unsafe_allow_html=True
)

# We try multiple common locations so the app works on HF Spaces / Streamlit Cloud.
MODEL_CANDIDATES = [
    "models/best_flower_model.keras",
    "best_flower_model.keras",
    "models/flower_model.keras",
    "flower_model.keras",
]
LABELS_CANDIDATES = [
    "models/labels.txt",
    "labels.txt",
    "models/labels.text",   # common typo fallback
    "labels.text",
]

IMG_SIZE = 224


def find_first_existing_path(candidates: list[str]) -> str | None:
    # # Return the first path that exists on disk (or None if none found).
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


MODEL_PATH = find_first_existing_path(MODEL_CANDIDATES)
LABELS_PATH = find_first_existing_path(LABELS_CANDIDATES)

if MODEL_PATH is None:
    st.error(
        "Model file not found.\n\n"
        "Expected one of:\n- " + "\n- ".join(MODEL_CANDIDATES) +
        "\n\nPlease upload/commit your model file into the Space."
    )
    st.stop()

if LABELS_PATH is None:
    st.error(
        "Labels file not found.\n\n"
        "Expected one of:\n- " + "\n- ".join(LABELS_CANDIDATES) +
        "\n\nPlease upload/commit your labels file into the Space."
    )
    st.stop()


# Load Model + Labels
@st.cache_resource
def load_model(model_path: str):
    # # Cache the model so it loads only once per session.
    return keras.models.load_model(model_path)


@st.cache_data
def load_labels(labels_path: str) -> list[str]:
    # # Load class names (one per line).
    with open(labels_path, "r", encoding="utf-8") as f:
        labels = [line.strip() for line in f.readlines() if line.strip()]
    return labels


model = load_model(MODEL_PATH)
labels = load_labels(LABELS_PATH)

# Basic sanity check: number of labels should match model output units.
try:
    output_units = int(model.output_shape[-1])
    if len(labels) != output_units:
        st.warning(
            f"Labels count ({len(labels)}) does not match model output units ({output_units}). "
            "Predictions may map to wrong names. Please verify labels.txt."
        )
except Exception:
    # # If output_shape is not available for some reason, just skip.
    pass

# Image Preprocessing

def prepare_image(pil_img: Image.Image) -> np.ndarray:
    # # Convert to RGB, resize, and apply EfficientNet preprocessing (must match training).
    img = pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img).astype("float32")
    arr = keras.applications.efficientnet.preprocess_input(arr)
    return np.expand_dims(arr, axis=0)

uploaded = st.file_uploader("Upload an image (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded is None:
    st.info("Upload an image to see predictions.")
    st.stop()

image = Image.open(uploaded)
st.image(image, caption="Uploaded image", use_container_width=True)

x = prepare_image(image)

with st.spinner("Predicting..."):
    preds = model.predict(x, verbose=0)[0]

# Top-5
top5_idx = preds.argsort()[-5:][::-1]
top5_scores = preds[top5_idx]

st.subheader("Top-5 Predictions")

for rank, (idx, score) in enumerate(zip(top5_idx, top5_scores), start=1):
    name = labels[idx] if idx < len(labels) else f"Class {idx}"
    st.write(f"**{rank}. {name}** — {score * 100:.2f}%")

# Optional: simple bar chart (Streamlit default styling)
chart_data = { (labels[i] if i < len(labels) else f"Class {i}") : float(preds[i]) for i in top5_idx }
st.bar_chart(chart_data)