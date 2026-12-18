import pathlib
import random
import matplotlib.image
import matplotlib.pyplot
import numpy as np
from PIL import Image

from Datasets import IMAGE_EXTENSIONS, get_data_dir


# This file contains utility functions for plotting
# Every plot is saved in results/ and the path is returned.
# Pass show=True (e.g. in the notebook) to also display it.


def _results_path(output_path, default_name):
    if output_path is None:
        output_path = pathlib.Path(__file__).parent / "results" / default_name
    else:
        output_path = pathlib.Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def _finish(figure, output_path, default_name, show):
    figure.tight_layout()
    output_path = _results_path(output_path, default_name)
    figure.savefig(output_path, bbox_inches="tight", dpi=120)
    if show:
        matplotlib.pyplot.show()
    matplotlib.pyplot.close(figure)
    return output_path


def _history_dict(history):
    return getattr(history, "history", history)


def plot_random_images(examples_per_class=3, seed=None, output_path=None):
    """
    Save a grid of random images, with one column for each dataset class.

    Returns the path to the saved plot.
    """

    if examples_per_class < 1:
        raise ValueError("examples_per_class must be at least 1")

    data_dir = get_data_dir()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    class_dirs = sorted(path for path in data_dir.iterdir() if path.is_dir())
    if not class_dirs:
        raise ValueError(f"No dataset class directories found in {data_dir}")

    rng = random.Random(seed)
    samples_by_class = []
    for class_dir in class_dirs:
        images = sorted(
            path
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if len(images) < examples_per_class:
            raise ValueError(
                f"Expected at least {examples_per_class} images in class "
                f"'{class_dir.name}', found {len(images)}"
            )
        samples_by_class.append((class_dir.name, rng.sample(images, examples_per_class)))

    figure, axes = matplotlib.pyplot.subplots(
        examples_per_class,
        len(class_dirs),
        figsize=(4 * len(class_dirs), 3 * examples_per_class),
        squeeze=False,
    )
    for column, (class_name, images) in enumerate(samples_by_class):
        axes[0, column].set_title(class_name)
        for row, image_path in enumerate(images):
            image = matplotlib.image.imread(image_path)
            axes[row, column].imshow(image)
            axes[row, column].axis("off")

    figure.tight_layout()
    if output_path is None:
        output_path = pathlib.Path(__file__).parent / "results" / "random_images_by_class.png"
    else:
        output_path = pathlib.Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, bbox_inches="tight")
    matplotlib.pyplot.close(figure)
    return output_path


def plot_history_accuracy(history, title="model", output_path=None, show=False):
    """
    Plots the training and validation accuracy over epochs.

    Parameters:
    history (dict): A dictionary containing 'accuracy' and 'val_accuracy' lists
                    (a Keras History object is also accepted).
    """
    print("Plotting training and validation accuracy...")
    h = _history_dict(history)
    epochs = range(1, len(h["accuracy"]) + 1)
    figure, axis = matplotlib.pyplot.subplots(figsize=(6.5, 4))
    axis.plot(epochs, h["accuracy"], "o-", label="train")
    axis.plot(epochs, h["val_accuracy"], "o-", label="validation")
    axis.set_title(f"{title} - accuracy"); axis.set_xlabel("epoch"); axis.legend(); axis.grid(alpha=0.3)
    return _finish(figure, output_path, f"{title}_accuracy.png", show)


def plot_history_loss(history, title="model", output_path=None, show=False):
    """
    Plots the training and validation loss (error) over epochs.
    """
    h = _history_dict(history)
    epochs = range(1, len(h["loss"]) + 1)
    figure, axis = matplotlib.pyplot.subplots(figsize=(6.5, 4))
    axis.plot(epochs, h["loss"], "o-", label="train")
    axis.plot(epochs, h["val_loss"], "o-", label="validation")
    axis.set_title(f"{title} - loss"); axis.set_xlabel("epoch"); axis.legend(); axis.grid(alpha=0.3)
    return _finish(figure, output_path, f"{title}_loss.png", show)


def plot_history(history, title="model", marker_epoch=None, output_path=None, show=False):
    """
    One figure with the loss and the accuracy curves, train vs. validation.

    Parameters:
    marker_epoch (int): Optional epoch to mark with a vertical line (e.g. start of fine-tuning).
    """
    h = _history_dict(history)
    epochs = range(1, len(h["loss"]) + 1)
    figure, axes = matplotlib.pyplot.subplots(1, 2, figsize=(13, 4))
    for axis, metric, name in ((axes[0], "loss", "loss (error)"), (axes[1], "accuracy", "accuracy")):
        axis.plot(epochs, h[metric], "o-", label="train")
        axis.plot(epochs, h[f"val_{metric}"], "o-", label="validation")
        if marker_epoch:
            axis.axvline(marker_epoch - 0.5, color="grey", linestyle="--", label="fine-tuning")
        axis.set_title(f"{title} - {name}"); axis.set_xlabel("epoch"); axis.legend(); axis.grid(alpha=0.3)
    return _finish(figure, output_path, f"{title}_curves.png", show)


def plot_architecture(model, output_path=None, show=False):
    """
    Block diagram of a model: one box per layer with its output shape and parameter count.
    Works without Graphviz.
    """
    layers = [layer for layer in model.layers if layer.__class__.__name__ != "InputLayer"]
    colors = {"Conv": "#8ecae6", "MaxPool": "#ffb703", "GlobalAverage": "#ffb703", "Dense": "#fb8500",
              "Dropout": "#d9d9d9", "BatchNorm": "#cdb4db", "Rescaling": "#b7e4c7",
              "Sequential": "#b7e4c7", "Functional": "#219ebc", "Flatten": "#ffd166"}
    figure, axis = matplotlib.pyplot.subplots(figsize=(7.5, 0.55 * len(layers) + 1))
    axis.set_xlim(0, 10); axis.set_ylim(0, len(layers) + 1); axis.axis("off")
    for index, layer in enumerate(layers):
        y = len(layers) - index
        kind = layer.__class__.__name__
        color = next((c for key, c in colors.items() if kind.startswith(key)), "#eeeeee")
        axis.add_patch(matplotlib.pyplot.Rectangle((0.5, y - 0.4), 9, 0.8, color=color, ec="black", lw=0.6))
        try:
            shape = str(tuple(layer.output.shape[1:]))
        except Exception:
            shape = ""
        axis.text(0.7, y, f"{kind}  ({layer.name})", va="center", fontsize=8.5)
        axis.text(9.3, y, f"{shape}   {layer.count_params():,} p", va="center", ha="right", fontsize=8.5)
        if index < len(layers) - 1:
            axis.annotate("", (5, y - 0.6), (5, y - 0.4), arrowprops=dict(arrowstyle="->", lw=0.8))
    input_shape = "x".join(str(d) for d in model.inputs[0].shape[1:])
    axis.set_title(f"{model.name} - input {input_shape} - {model.count_params():,} parameters")
    return _finish(figure, output_path, f"{model.name}_architecture.png", show)


def plot_dataset_summary(scan, output_path=None, show=False):
    """
    Number of usable images per category and distribution of image sizes.
    """
    usable = scan[scan["ok"]]
    figure, axes = matplotlib.pyplot.subplots(1, 2, figsize=(13, 4))
    usable["source"].value_counts().sort_index().plot.bar(ax=axes[0], color="steelblue")
    axes[0].set_title("Usable images per category"); axes[0].set_ylabel("count")
    for source, group in usable.groupby("source"):
        axes[1].scatter(group["width"], group["height"], s=4, alpha=0.4, label=source)
    axes[1].set_xscale("log"); axes[1].set_yscale("log")
    axes[1].set_title("Image dimensions"); axes[1].set_xlabel("width"); axes[1].set_ylabel("height")
    axes[1].legend(markerscale=4)
    return _finish(figure, output_path, "dataset_summary.png", show)


def plot_confusion_matrix(matrix, title="Confusion matrix", labels=("other", "photo"), output_path=None,
                          show=False):
    """
    Confusion matrix with counts and row percentages.
    """
    figure, axis = matplotlib.pyplot.subplots(figsize=(2.1 + 1.2 * len(labels), 1.6 + 1.2 * len(labels)))
    axis.imshow(matrix, cmap="Blues")
    for (i, j), value in np.ndenumerate(matrix):
        share = value / matrix[i].sum() if matrix[i].sum() else 0
        axis.text(j, i, f"{value}\n({share:.1%})", ha="center", va="center",
                  color="white" if value > matrix.max() / 2 else "black")
    axis.set_xticks(range(len(labels)), labels); axis.set_yticks(range(len(labels)), labels)
    axis.set_xlabel("predicted"); axis.set_ylabel("true"); axis.set_title(title)
    return _finish(figure, output_path, "confusion_matrix.png", show)


def plot_errors_by_source(table, output_path=None, show=False):
    """
    Horizontal bar chart of the error rate per source category (output of trainer.errors_by_source).
    """
    figure, axis = matplotlib.pyplot.subplots(figsize=(7, 3))
    table["error_rate"].sort_values().plot.barh(ax=axis, color="indianred")
    axis.set_title("Test error rate per category"); axis.set_xlabel("error rate")
    return _finish(figure, output_path, "errors_by_source.png", show)


def plot_misclassified(results, count=12, output_path=None, show=False):
    """
    The most confident mistakes of the model (output of trainer.predict_frame).
    """
    errors = results[results["error"]].copy()
    if errors.empty:
        print("No misclassified images.")
        return None
    errors["confidence"] = (errors["prob"] - 0.5).abs()
    errors = errors.sort_values("confidence", ascending=False).head(count)
    columns = 6
    rows = int(np.ceil(len(errors) / columns))
    figure, axes = matplotlib.pyplot.subplots(rows, columns, figsize=(2.4 * columns, 2.7 * rows), squeeze=False)
    for axis in axes.ravel():
        axis.axis("off")
    for axis, (_, row) in zip(axes.ravel(), errors.iterrows()):
        axis.imshow(Image.open(row["path"]).convert("RGB"))
        axis.set_title(f"{row['source']}\np(photo)={row['prob']:.2f}", fontsize=8)
    return _finish(figure, output_path, "misclassified.png", show)
