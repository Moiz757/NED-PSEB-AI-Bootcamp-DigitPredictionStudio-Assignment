"""All figures, drawn straight to PNG files."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "legend.frameon": False,
})


def _save(figure, path):
    figure.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def plot_learning_curves(history, best_epoch, name, path):
    """Training against validation, for loss and for accuracy."""
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for axis, metric in zip(axes, ["loss", "accuracy"]):
        for part, label, color in [("train", "Training", SERIES[0]), ("val", "Validation", SERIES[1])]:
            axis.plot(epochs, [row[part][metric] for row in history], color=color, lw=2, label=label)
        axis.axvline(best_epoch, color=MUTED, lw=1, ls="--", label=f"Saved epoch ({best_epoch})")
        axis.set(title=metric.capitalize(), xlabel="Epoch")
        axis.legend()
    axes[0].set_yscale("log")
    axes[0].set_title("Loss (log scale)")
    axes[1].set_ylim(0.85, 1.003)
    figure.suptitle(f"Learning curves: {name}", x=0.01, ha="left", fontweight="bold")
    _save(figure, path)


def plot_candidates(runs, path):
    """Validation loss per epoch for every candidate, with its best epoch marked."""
    figure, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    for (name, run), color in zip(runs.items(), SERIES):
        epochs = [row["epoch"] for row in run["history"]]
        axis.plot(epochs, [row["val"]["loss"] for row in run["history"]], color=color, lw=2, label=name)
        axis.plot(run["best"]["epoch"], run["best"]["val"]["loss"], "o", color=color, ms=9,
                  mec="white", mew=2)
    axis.set(title="Validation loss by candidate (dot = best epoch)", xlabel="Epoch",
             ylabel="Loss (log scale)", yscale="log")
    axis.legend()
    _save(figure, path)


def plot_confusion(matrix, class_names, path):
    """Counts of true (row) against predicted (column) digits."""
    figure, axis = plt.subplots(figsize=(6, 5.6), layout="constrained")
    axis.imshow(matrix, cmap=BLUES)
    for row in range(len(matrix)):
        for column in range(len(matrix)):
            count = matrix[row][column]
            if count:
                dark = count > max(max(r) for r in matrix) * 0.45
                axis.text(column, row, count, ha="center", va="center",
                          color="white" if dark else INK)
    axis.set(title="Held-out test set: confusion matrix", xlabel="Predicted digit",
             ylabel="True digit", xticks=range(10), yticks=range(10),
             xticklabels=class_names, yticklabels=class_names)
    axis.grid(False)
    _save(figure, path)


def plot_examples(examples, title, path, columns=5):
    """A grid of digits, each titled with its true and predicted label."""
    rows = max(1, -(-len(examples) // columns))
    figure, axes = plt.subplots(rows, columns, figsize=(columns * 1.9, rows * 2.3 + 0.3),
                                squeeze=False, layout="constrained")
    for axis in axes.flat:
        axis.axis("off")
    for axis, item in zip(axes.flat, examples):
        axis.imshow(item["image"], cmap="gray_r", vmin=0, vmax=16)
        axis.set_title(
            f"true {item['true']}, predicted {item['predicted']}\nscore {item['confidence']:.0%}",
            fontsize=9, fontweight="normal", loc="center",
        )
    figure.suptitle(title, x=0.01, ha="left", fontweight="bold")
    _save(figure, path)
