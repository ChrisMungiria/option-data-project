# This file contains utility functions for plotting
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay


def plot_history_accuracy(history, model_name="Model", save_dir="results"):
    """Plots training and validation accuracy over epochs."""
    os.makedirs(save_dir, exist_ok=True)
    hist = history.history if hasattr(history, "history") else history

    plt.figure(figsize=(7, 5))
    plt.plot(hist["accuracy"], label="Train Accuracy")
    plt.plot(hist["val_accuracy"], label="Val Accuracy")
    plt.title(f"{model_name} — Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{model_name}_accuracy.png"), dpi=150)
    plt.close()


def plot_history_loss(history, model_name="Model", save_dir="results"):
    """Plots training and validation loss over epochs."""
    os.makedirs(save_dir, exist_ok=True)
    hist = history.history if hasattr(history, "history") else history

    plt.figure(figsize=(7, 5))
    plt.plot(hist["loss"], label="Train Loss")
    plt.plot(hist["val_loss"], label="Val Loss")
    plt.title(f"{model_name} — Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Binary Cross-Entropy Loss")
    plt.legend(loc="upper right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{model_name}_loss.png"), dpi=150)
    plt.close()


def plot_confusion_matrix(cm, class_names, model_name="Model", save_dir="results", filename=None):
    """Plots and saves the confusion matrix."""
    os.makedirs(save_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap="Blues", ax=ax, values_format="d")
    ax.set_title(f"{model_name} — Confusion Matrix")
    plt.tight_layout()
    output_name = filename or f"{model_name}_confusion_matrix.png"
    plt.savefig(os.path.join(save_dir, output_name), dpi=150)
    plt.close()


def plot_sample_images(dataset, class_names, num_images=9):
    """Displays a 3x3 grid of sample images from a single batch."""
    images, labels = next(iter(dataset))
    plt.figure(figsize=(8, 8))
    count = min(num_images, len(images))
    for i in range(count):
        plt.subplot(3, 3, i + 1)
        plt.imshow(images[i].numpy().astype("uint8"))
        plt.title(class_names[int(labels[i].numpy())])
        plt.axis("off")
    plt.tight_layout()
    plt.show()