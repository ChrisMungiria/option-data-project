# This file contains utility functions for plotting

from pathlib import Path

import matplotlib.pyplot as plt


RESULTS_DIR = Path(__file__).parent / "results"


def _save_plot(filename):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RESULTS_DIR / filename
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    return output_path


def plot_history_accuracy(history):
    epochs = range(1, len(history.history["accuracy"]) + 1)

    plt.figure()
    plt.plot(epochs, history.history["accuracy"], label="Training accuracy")
    plt.plot(epochs, history.history["val_accuracy"], label="Validation accuracy")
    plt.title("Model accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    return _save_plot("model_accuracy.png")


def plot_history_loss(history):
    epochs = range(1, len(history.history["loss"]) + 1)

    plt.figure()
    plt.plot(epochs, history.history["loss"], label="Training loss")
    plt.plot(epochs, history.history["val_loss"], label="Validation loss")
    plt.title("Model loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    return _save_plot("model_loss.png")