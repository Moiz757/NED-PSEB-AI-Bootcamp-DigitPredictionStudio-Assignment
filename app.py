"""Streamlit interface:  streamlit run app.py"""
import json

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from data_utils import ARTIFACTS, MAX_PIXEL, PROJECT
from inference import load_model, open_image, predict_image

LOW_SCORE = 0.70
SAMPLES = PROJECT / "sample_images"

st.set_page_config(page_title="Digit Prediction Studio", page_icon="🔢", layout="centered")


@st.cache_resource
def get_model():
    """Load the checkpoint once and reuse it across reruns."""
    return load_model()


def enlarge(image, side=240):
    """Scale a tiny image up with hard pixel edges so it can be seen."""
    return image.resize((side, side), Image.Resampling.NEAREST)


def sample_label(path):
    kind, digit = path.stem.split("_")[:2]
    return f"Digit {digit}" if kind == "digit" else f"Digit {digit} (hard example)"


def choose_image():
    """Return (image, true label or None), or (None, None) when nothing is chosen."""
    samples = sorted(SAMPLES.glob("*.png"))
    source = st.radio("Image source", ["Sample image", "Upload my own"], horizontal=True)
    if source == "Sample image":
        if not samples:
            st.info("No sample images found. Run `python evaluate.py`, or upload your own.")
            return None, None
        path = st.selectbox("Sample from the held-out test set", samples, format_func=sample_label)
        return Image.open(path), path.stem.split("_")[1]

    upload = st.file_uploader(
        "One handwritten digit, PNG or JPEG", type=["png", "jpg", "jpeg"],
        help="Works best with one dark, upright digit on plain, light paper.",
    )
    if upload is None:
        st.caption("Tip: write one large digit on plain paper and crop the photo to the paper.")
        return None, None
    return open_image(upload.getvalue()), None


def show_prediction(image, truth, result):
    left, middle, right = st.columns(3)
    with left:
        st.caption("Your image")
        st.image(enlarge(image) if image.size == (8, 8) else image, width=200)
    with middle:
        st.caption("What the model sees (8 × 8)")
        pixels = np.rint(255 - result["model_input"] / MAX_PIXEL * 255).astype(np.uint8)
        st.image(enlarge(Image.fromarray(pixels)), width=200)
    with right:
        st.metric("Predicted digit", result["label"])
        st.metric("Model score", f"{result['confidence']:.1%}")

    if truth is not None:
        if truth == result["label"]:
            st.success(f"Correct: the true label is {truth}.")
        else:
            st.error(f"Wrong: the true label is {truth}.")
    if result["confidence"] < LOW_SCORE:
        st.warning("Low score: the model is unsure, so treat this prediction as a guess.")

    st.subheader("Score for each digit")
    scores = pd.DataFrame(
        {"Digit": list(result["probabilities"]), "Score": list(result["probabilities"].values())}
    )
    st.bar_chart(scores, x="Digit", y="Score", color="#257de0", height=240)
    st.caption(
        "Scores add up to 100% across the ten digits. The model always picks a digit, even for "
        "a letter or a photo of a cat, and it can be confidently wrong."
    )


def show_model_details(bundle):
    with st.expander("How good is this model?"):
        st.write(
            f"Configuration **{bundle.config['name']}**, saved at epoch {bundle.best_epoch}. "
            f"Validation accuracy: {bundle.val_metrics['accuracy']:.1%}."
        )
        results = ARTIFACTS / "test_metrics.json"
        if results.exists():
            metrics = json.loads(results.read_text())
            st.write(
                f"Held-out test accuracy: **{metrics['accuracy']:.1%}** "
                f"({metrics['correct']} of {metrics['test_images']} images)."
            )
        for name in ["confusion_matrix.png", "learning_curves.png"]:
            if (ARTIFACTS / name).exists():
                st.image(str(ARTIFACTS / name))


st.title("Digit Prediction Studio")
st.write("A small neural network that recognises one handwritten digit, 0 to 9.")

try:
    model_bundle = get_model()
except FileNotFoundError:
    st.error("There is no trained model yet. Run this command, then reload the page:")
    st.code("python train.py", language="bash")
    st.stop()

try:
    chosen_image, true_label = choose_image()
    if chosen_image is not None:
        show_prediction(chosen_image, true_label, predict_image(chosen_image, model_bundle))
except ValueError as error:
    st.error(str(error))

show_model_details(model_bundle)
