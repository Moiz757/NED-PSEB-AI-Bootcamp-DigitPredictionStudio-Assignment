"""
Evaluate the saved checkpoint on the held-out test set:  python evaluate.py

Run this once, after train.py has fixed every choice. If results already exist the
script refuses to run, so the test set cannot quietly become a tuning tool.
"""
import json
import shutil
import sys

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from data_utils import ARTIFACTS, MAX_PIXEL, PROJECT, load_split
from inference import load_model, predict_probabilities
from plots import plot_confusion, plot_examples

RESULT_PATH = ARTIFACTS / "test_metrics.json"
SAMPLES = PROJECT / "sample_images"
DOCS = PROJECT / "docs"


def wilson_interval(correct, total, z=1.96):
    """95% interval for an accuracy measured on `total` images."""
    p = correct / total
    centre = p + z**2 / (2 * total)
    margin = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2))
    return [(centre - margin) / (1 + z**2 / total), (centre + margin) / (1 + z**2 / total)]


def save_samples(features, labels, rows, wrong):
    """Export the first test image of each digit, plus up to three misclassified ones."""
    SAMPLES.mkdir(exist_ok=True)
    chosen = {f"digit_{d}.png": np.flatnonzero(labels == d)[0] for d in range(10)}
    for index in wrong[:3]:
        chosen[f"hard_{labels[index]}_row{rows[index]}.png"] = index
    for name, index in chosen.items():
        pixels = np.rint(features[index].reshape(8, 8) / MAX_PIXEL * 255).astype(np.uint8)
        Image.fromarray(pixels).save(SAMPLES / name)


def main():
    if RESULT_PATH.exists():
        sys.exit(
            f"The test set was already evaluated: {RESULT_PATH}\n"
            "Delete that file only if you retrained for a reason unrelated to test results."
        )
    bundle = load_model()
    features, labels, rows = load_split("test")
    probabilities = predict_probabilities(features, bundle)
    predicted, scores = probabilities.argmax(axis=1), probabilities.max(axis=1)

    correct = int((predicted == labels).sum())
    # Most confident mistakes first: these are the most informative.
    wrong = sorted(np.flatnonzero(predicted != labels), key=lambda i: -scores[i])
    matrix = confusion_matrix(labels, predicted, labels=range(10)).tolist()
    report = classification_report(
        labels, predicted, target_names=bundle.class_names, output_dict=True, zero_division=0
    )
    metrics = {
        "model": bundle.config["name"],
        "test_images": len(labels),
        "correct": correct,
        "accuracy": accuracy_score(labels, predicted),
        "accuracy_95_interval": wilson_interval(correct, len(labels)),
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class": {name: report[name] for name in bundle.class_names},
        "confusion_matrix": matrix,
        "errors": [
            {
                "dataset_row": int(rows[i]), "true": int(labels[i]),
                "predicted": int(predicted[i]), "confidence": float(scores[i]),
                "true_class_probability": float(probabilities[i, labels[i]]),
            }
            for i in wrong
        ],
        "mean_confidence_correct": float(scores[predicted == labels].mean()),
        "correct_below_70_percent": int(((scores < 0.7) & (predicted == labels)).sum()),
    }
    RESULT_PATH.write_text(json.dumps(metrics, indent=2))

    def example(i):
        return {"image": features[i].reshape(8, 8), "true": labels[i],
                "predicted": predicted[i], "confidence": scores[i]}

    plot_confusion(matrix, bundle.class_names, ARTIFACTS / "confusion_matrix.png")
    if wrong:
        plot_examples([example(i) for i in wrong[:10]], "Test errors, most confident first",
                      ARTIFACTS / "test_errors.png")
    firsts = [np.flatnonzero((labels == d) & (predicted == d))[0] for d in range(10)]
    plot_examples([example(i) for i in firsts], "Correct test predictions",
                  ARTIFACTS / "test_correct.png")
    save_samples(features, labels, rows, wrong)

    # artifacts/ is not committed, so keep small copies for the README.
    DOCS.mkdir(exist_ok=True)
    for name in ["learning_curves.png", "candidate_comparison.png", "confusion_matrix.png",
                 "test_errors.png", "test_correct.png", "training_report.json",
                 "test_metrics.json"]:
        if (ARTIFACTS / name).exists():
            shutil.copy(ARTIFACTS / name, DOCS / name)

    low, high = metrics["accuracy_95_interval"]
    print(f"Test accuracy {metrics['accuracy']:.4f} ({correct}/{len(labels)}), "
          f"95% interval {low:.3f} to {high:.3f}")
    print(f"Test macro-F1 {metrics['macro_f1']:.4f}")
    for name in bundle.class_names:
        row = report[name]
        print(f"  {name}: precision {row['precision']:.3f}  recall {row['recall']:.3f}  "
              f"F1 {row['f1-score']:.3f}  images {int(row['support'])}")
    for error in metrics["errors"]:
        print(f"  row {error['dataset_row']}: true {error['true']}, predicted "
              f"{error['predicted']} (score {error['confidence']:.2f})")


if __name__ == "__main__":
    main()
