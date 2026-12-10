import pathlib
import random
import matplotlib.image
import matplotlib.pyplot

from Datasets import IMAGE_EXTENSIONS, get_data_dir


# This file contains utility functions for plotting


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


def plot_history_accuracy(history):
    """
    Plots the training and validation accuracy over epochs.

    Parameters:
    history (dict): A dictionary containing 'accuracy' and 'val_accuracy' lists.
    """
    print("Plotting training and validation accuracy...")
