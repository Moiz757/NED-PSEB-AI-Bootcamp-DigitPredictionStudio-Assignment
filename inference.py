"""
Reusable inference, shared by app.py, api.py, evaluate.py and probe_uploads.py.

    from inference import load_model, predict_image
    bundle = load_model()
    result = predict_image(Image.open("my_digit.png"), bundle)
    result["label"], result["confidence"]

From the command line:  python inference.py sample_images/digit_3.png
"""
import io
import sys
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from scipy import ndimage

from data_utils import ARTIFACTS, MAX_PIXEL
from model import DigitMLP, to_tensor

CHECKPOINT_PATH = ARTIFACTS / "best_model.pt"
MAX_SIDE = 4096       # pixels; larger uploads are rejected before decoding
MIN_CONTRAST = 40     # grey levels between ink and paper; less means "blank"


@dataclass
class ModelBundle:
    model: DigitMLP
    config: dict
    class_names: list
    best_epoch: int
    val_metrics: dict


def load_model(path=CHECKPOINT_PATH):
    """Rebuild the network from the saved config and load the saved weights."""
    if not path.exists():
        raise FileNotFoundError(f"No checkpoint at {path}. Train it first: python train.py")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = DigitMLP(saved["config"]["hidden_sizes"], saved["config"]["dropout"])
    model.load_state_dict(saved["state_dict"])
    model.eval()  # switches dropout off
    return ModelBundle(
        model, saved["config"], saved["class_names"], saved["best_epoch"], saved["val_metrics"]
    )


def open_image(data):
    """Decode uploaded bytes, raising ValueError with a readable message if unusable."""
    try:
        image = Image.open(io.BytesIO(data))
        if image.format not in {"PNG", "JPEG"}:
            raise ValueError("Please use a PNG or JPEG image.")
        if max(image.size) > MAX_SIDE:
            raise ValueError(f"Please use an image no larger than {MAX_SIDE} x {MAX_SIDE} pixels.")
        image.load()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError("This file could not be read as an image.") from error
    return ImageOps.exif_transpose(image)  # respect phone rotation


def _to_grey(image):
    """Flatten any transparency onto white paper and convert to 0..255 grey."""
    if image.mode in {"RGBA", "LA", "PA"} or "transparency" in image.info:
        image = image.convert("RGBA")
        paper = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(paper, image)
    return np.asarray(image.convert("L"), dtype=np.float32)


def _otsu_threshold(grey):
    """Grey level that best separates the pixels into two groups."""
    counts = np.bincount(grey.astype(np.uint8).ravel(), minlength=256).astype(np.float64)
    levels = np.arange(256)
    below = np.cumsum(counts)
    above = below[-1] - below
    sum_below = np.cumsum(counts * levels)
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = sum_below / below - (sum_below[-1] - sum_below) / above
    separation = np.nan_to_num(below * above * gap**2, posinf=0.0, neginf=0.0)
    best = np.flatnonzero(separation == separation.max())
    return best.mean()  # middle of a flat maximum


def _remove_specks(ink):
    """Drop separate blobs smaller than 10% of the largest one (dust, stray dots)."""
    blobs, _ = ndimage.label(ink, structure=np.ones((3, 3)))
    sizes = np.bincount(blobs.ravel())
    sizes[0] = 0  # blob 0 is the background
    return (sizes >= 0.10 * sizes.max())[blobs] & ink


def preprocess_image(image):
    """Turn an image of one digit into the dataset's 8x8 grid of 0..16 ink counts.

    An 8x8 image is taken to be in dataset format already (bright = ink). Anything
    else follows the dataset's own recipe: separate ink from paper, drop specks,
    crop to the digit, fit it into 32x32, then count the ink in each 4x4 block.
    """
    if not isinstance(image, Image.Image):
        raise ValueError("Expected a PIL image.")
    if min(image.size) < 8 or max(image.size) > MAX_SIDE:
        raise ValueError(f"Image sides must be between 8 and {MAX_SIDE} pixels.")
    grey = _to_grey(image)
    if image.size == (8, 8):
        return np.rint(grey / 255 * MAX_PIXEL).astype(np.float32)

    if np.ptp(grey) < MIN_CONTRAST:
        raise ValueError("No digit found: the image is blank or has too little contrast.")
    threshold = _otsu_threshold(grey)
    border = np.concatenate([grey[0], grey[-1], grey[:, 0], grey[:, -1]])
    dark_ink = np.median(border) > threshold  # the border is assumed to be paper
    ink = _remove_specks(grey <= threshold if dark_ink else grey > threshold)

    rows, columns = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    cropped = ink[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]
    height, width = cropped.shape
    scale = 32 / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = Image.fromarray(cropped.astype(np.float32)).resize(size, Image.Resampling.BOX)

    canvas = np.zeros((32, 32), dtype=np.float32)
    top, left = (32 - size[1]) // 2, (32 - size[0]) // 2
    canvas[top:top + size[1], left:left + size[0]] = np.asarray(resized)
    ink_counts = canvas.reshape(8, 4, 8, 4).sum(axis=(1, 3))
    return np.clip(np.rint(ink_counts), 0, MAX_PIXEL).astype(np.float32)


def predict_probabilities(features, bundle):
    """Class probabilities, shape (n, 10), for raw 0..16 features of shape (n, 64)."""
    with torch.inference_mode():
        return torch.softmax(bundle.model(to_tensor(features)), dim=1).numpy()


def predict_image(image, bundle):
    """Preprocess one PIL image and return its label, score and all ten probabilities."""
    grid = preprocess_image(image)
    probabilities = predict_probabilities(grid, bundle)[0]
    best = int(probabilities.argmax())
    return {
        "label": bundle.class_names[best],
        "confidence": float(probabilities[best]),
        "probabilities": dict(zip(bundle.class_names, map(float, probabilities))),
        "model_input": grid,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python inference.py IMAGE [IMAGE ...]")
    loaded = load_model()
    for filename in sys.argv[1:]:
        with open(filename, "rb") as file:
            outcome = predict_image(open_image(file.read()), loaded)
        print(f"{filename}: digit {outcome['label']} (score {outcome['confidence']:.1%})")
