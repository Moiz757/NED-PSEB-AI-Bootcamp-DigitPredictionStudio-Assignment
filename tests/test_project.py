"""Contract tests:  python -m pytest -q   (no trained checkpoint needed)"""
import io
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw, ImageOps
from sklearn.datasets import load_digits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_utils import CLASS_NAMES, make_split_indices  # noqa: E402
from inference import ModelBundle, open_image, predict_image, preprocess_image  # noqa: E402
from model import DigitMLP, to_tensor  # noqa: E402
from train import augment  # noqa: E402


@pytest.fixture
def bundle():
    torch.manual_seed(0)
    return ModelBundle(DigitMLP([8], 0.5).eval(), {}, CLASS_NAMES, 1, {})


@pytest.fixture
def drawing():
    """A dark ring on white paper, roughly a zero."""
    image = Image.new("L", (200, 200), 255)
    ImageDraw.Draw(image).ellipse((60, 40, 140, 160), outline=0, width=18)
    return image


def test_split_is_disjoint_complete_stratified_and_repeatable():
    labels = load_digits().target
    parts = make_split_indices(labels)
    joined = np.concatenate(parts)
    assert len(joined) == len(set(joined)) == len(labels)
    for part in parts:
        share = np.bincount(labels[part], minlength=10) / len(part)
        assert share.min() > 0.08 and share.max() < 0.12
    assert all(np.array_equal(a, b) for a, b in zip(parts, make_split_indices(labels)))


def test_no_identical_image_crosses_splits():
    digits = load_digits()
    train, val, test = (
        {row.tobytes() for row in digits.data[part]} for part in make_split_indices(digits.target)
    )
    assert not (train & val or train & test or val & test)


def test_model_output_shape_and_input_scaling():
    x = to_tensor(np.full((3, 64), 16))
    assert x.min() == x.max() == 1.0
    assert DigitMLP([128, 64], 0.2)(x).shape == (3, 10)


def test_dataset_format_image_round_trips_exactly():
    grid = load_digits().images[0]
    image = Image.fromarray(np.rint(grid / 16 * 255).astype(np.uint8))
    assert np.array_equal(preprocess_image(image), grid)


def test_preprocessing_counts_ink_per_block():
    """A 32x32 bitmap that already fills the frame must reduce to plain 4x4 counts."""
    ink = np.random.default_rng(0).random((32, 32)) > 0.5
    ink[0] = ink[-1] = ink[:, 0] = ink[:, -1] = False  # paper border fixes the polarity
    ink[1, 1] = ink[30, 30] = True
    padded = np.pad(ink[1:31, 1:31], 1)
    grid = preprocess_image(Image.fromarray(np.where(padded, 0, 255).astype(np.uint8)))
    assert grid.shape == (8, 8) and grid.min() >= 0 and grid.max() <= 16
    assert grid.sum() / 1024 == pytest.approx(ink.sum() / 900, abs=0.02)


def test_ink_colour_position_and_mode_do_not_matter(drawing):
    expected = preprocess_image(drawing)
    moved = Image.new("L", (400, 300), 255)
    moved.paste(drawing, (170, 90))
    transparent = Image.new("RGBA", drawing.size, (0, 0, 0, 0))
    transparent.putalpha(ImageOps.invert(drawing))
    for variant in (ImageOps.invert(drawing), moved, drawing.convert("RGB"), transparent):
        assert np.array_equal(preprocess_image(variant), expected)


def test_small_specks_are_ignored(drawing):
    expected = preprocess_image(drawing)
    ImageDraw.Draw(drawing).ellipse((5, 5, 11, 11), fill=0)
    assert np.array_equal(preprocess_image(drawing), expected)


def test_unusable_images_are_rejected():
    for image in (Image.new("L", (100, 100), 255), Image.new("L", (5, 100)), None, "text"):
        with pytest.raises(ValueError):
            preprocess_image(image)
    with pytest.raises(ValueError):
        open_image(b"not an image")
    huge = io.BytesIO()
    Image.new("L", (5000, 10)).save(huge, "PNG")
    with pytest.raises(ValueError):
        open_image(huge.getvalue())


def test_prediction_contract(bundle, drawing):
    result = predict_image(drawing, bundle)
    assert result["label"] in CLASS_NAMES
    assert list(result["probabilities"]) == CLASS_NAMES
    assert sum(result["probabilities"].values()) == pytest.approx(1, abs=1e-5)
    assert result["confidence"] == max(result["probabilities"].values())
    assert predict_image(drawing, bundle)["probabilities"] == result["probabilities"]


def test_augmentation_keeps_shape_and_range():
    batch = to_tensor(load_digits().data[:16])
    changed = augment(batch, torch.Generator().manual_seed(0))
    assert changed.shape == batch.shape and not torch.equal(changed, batch)
    assert changed.min() >= 0 and changed.max() <= 1 + 1e-6
    # Small distortions only: each digit still resembles itself.
    assert torch.nn.functional.cosine_similarity(changed, batch).min() > 0.6
