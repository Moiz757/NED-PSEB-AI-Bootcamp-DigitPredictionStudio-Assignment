"""
Train the digit classifier:  python train.py

1. Build the fixed train / validation / test split.
2. Score two baselines on validation.
3. Train four candidate MLPs, keeping each one's lowest-validation-loss epoch.
4. Save the candidate with the lowest validation loss, its config and its curves.

The test split is written to disk here but never loaded. See evaluate.py.
"""
import copy
import json
import platform
import time

import numpy as np
import sklearn
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data_utils import ARTIFACTS, CLASS_NAMES, MAX_PIXEL, SEED, load_split, prepare_data
from model import DigitMLP, to_tensor
from plots import plot_candidates, plot_learning_curves

DEVICE = torch.device("cpu")  # small enough that a GPU would not help

COMMON = {
    "optimizer": "AdamW",
    "loss": "CrossEntropyLoss",
    "learning_rate": 1e-3,
    "batch_size": 32,
    "max_epochs": 150,
    "patience": 20,
    "seed": SEED,
}
CANDIDATES = {
    "small": {"hidden_sizes": [64], "dropout": 0.0, "weight_decay": 0.0, "augment": False},
    "wide": {"hidden_sizes": [128, 64], "dropout": 0.0, "weight_decay": 0.0, "augment": False},
    "wide_regularized": {
        "hidden_sizes": [128, 64], "dropout": 0.2, "weight_decay": 1e-2, "augment": False,
    },
    "wide_augmented": {
        "hidden_sizes": [128, 64], "dropout": 0.2, "weight_decay": 1e-2, "augment": True,
    },
}


def augment(batch, generator):
    """Randomly rotate (±10°), scale (±8%) and shift (±0.6 pixel) each 8x8 digit."""
    n = len(batch)

    def uniform(limit):
        return (torch.rand(n, generator=generator) * 2 - 1) * limit

    angle, scale = torch.deg2rad(uniform(10.0)), 1 + uniform(0.08)
    # affine_grid measures position from -1 to 1, so one of 8 pixels is 0.25.
    dx, dy = uniform(0.6 * 0.25), uniform(0.6 * 0.25)
    cos, sin = torch.cos(angle) * scale, torch.sin(angle) * scale
    theta = torch.stack(
        [torch.stack([cos, -sin, dx], dim=1), torch.stack([sin, cos, dy], dim=1)], dim=1
    )
    images = batch.view(n, 1, 8, 8)
    grid = nn.functional.affine_grid(theta, images.shape, align_corners=False)
    return nn.functional.grid_sample(images, grid, align_corners=False).view(n, 64)


def measure(model, x, y):
    """Loss, accuracy and macro-F1 with dropout and augmentation switched off."""
    model.eval()
    with torch.inference_mode():
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y).item()
        predicted = logits.argmax(dim=1)
    return {
        "loss": loss,
        "accuracy": accuracy_score(y, predicted),
        "macro_f1": f1_score(y, predicted, average="macro"),
    }


def train_candidate(name, settings, train_xy, val_xy):
    """Train one configuration and return its best epoch, weights and history."""
    config = {**COMMON, **settings, "name": name, "device": str(DEVICE)}
    torch.manual_seed(SEED)
    batches = torch.Generator().manual_seed(SEED)
    transforms = torch.Generator().manual_seed(SEED)

    model = DigitMLP(config["hidden_sizes"], config["dropout"]).to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    loss_function = nn.CrossEntropyLoss()
    loader = DataLoader(
        TensorDataset(*train_xy), batch_size=config["batch_size"], shuffle=True, generator=batches
    )

    history, best, best_weights = [], None, None
    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        for x, y in loader:
            if config["augment"]:
                x = augment(x, transforms)
            optimizer.zero_grad()
            loss_function(model(x), y).backward()
            optimizer.step()

        train_metrics, val_metrics = measure(model, *train_xy), measure(model, *val_xy)
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        if best is None or val_metrics["loss"] < best["val"]["loss"]:
            best, best_weights = history[-1], copy.deepcopy(model.state_dict())
        elif epoch - best["epoch"] >= config["patience"]:
            break  # validation loss has stopped improving
    return {"config": config, "history": history, "best": best, "weights": best_weights}


def score_baselines(train_x, train_y, val_x, val_y):
    """Majority class, plus logistic regression as a tougher bar to clear."""
    majority = np.full_like(val_y, np.bincount(train_y).argmax())
    linear = LogisticRegression(max_iter=2000).fit(train_x / MAX_PIXEL, train_y)
    return {
        name: {
            "val_accuracy": accuracy_score(val_y, predicted),
            "val_macro_f1": f1_score(val_y, predicted, average="macro", zero_division=0),
        }
        for name, predicted in {
            "majority_class": majority,
            "logistic_regression": linear.predict(val_x / MAX_PIXEL),
        }.items()
    }


def main():
    # One thread and deterministic operations make repeat runs match.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ARTIFACTS.mkdir(exist_ok=True)

    prepare_data()
    train_x, train_y, _ = load_split("train")
    val_x, val_y, _ = load_split("val")
    print(f"Train: {len(train_y)} images   Validation: {len(val_y)} images")

    baselines = score_baselines(train_x, train_y, val_x, val_y)
    for name, scores in baselines.items():
        print(f"Baseline {name:<20} val accuracy {scores['val_accuracy']:.4f}")

    train_xy = (to_tensor(train_x), torch.from_numpy(train_y))
    val_xy = (to_tensor(val_x), torch.from_numpy(val_y))
    runs, started = {}, time.perf_counter()
    for name, settings in CANDIDATES.items():
        run = runs[name] = train_candidate(name, settings, train_xy, val_xy)
        best = run["best"]
        print(
            f"{name:<17} best epoch {best['epoch']:>3} of {len(run['history']):>3}   "
            f"val loss {best['val']['loss']:.4f}   val accuracy {best['val']['accuracy']:.4f}"
        )
    seconds = time.perf_counter() - started

    winner = min(runs, key=lambda name: runs[name]["best"]["val"]["loss"])
    chosen = runs[winner]
    versions = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
    }
    torch.save(
        {
            "state_dict": chosen["weights"],
            "config": chosen["config"],
            "class_names": CLASS_NAMES,
            "best_epoch": chosen["best"]["epoch"],
            "val_metrics": chosen["best"]["val"],
            "versions": versions,
        },
        ARTIFACTS / "best_model.pt",
    )
    report = {
        "selected": winner,
        "selection_rule": "lowest validation loss",
        "split_sizes": {"train": len(train_y), "val": len(val_y)},
        "baselines": baselines,
        "candidates": {
            name: {"config": run["config"], "epochs_run": len(run["history"]), "best": run["best"]}
            for name, run in runs.items()
        },
        "training_seconds": round(seconds, 1),
        "versions": versions,
    }
    (ARTIFACTS / "training_report.json").write_text(json.dumps(report, indent=2))
    (ARTIFACTS / "history.json").write_text(
        json.dumps({name: run["history"] for name, run in runs.items()}, indent=2)
    )
    plot_learning_curves(
        chosen["history"], chosen["best"]["epoch"], winner, ARTIFACTS / "learning_curves.png"
    )
    plot_candidates(runs, ARTIFACTS / "candidate_comparison.png")
    print(f"\nSelected {winner} (trained all candidates in {seconds:.1f} s)")
    print(f"Saved {ARTIFACTS / 'best_model.pt'}")


if __name__ == "__main__":
    main()
