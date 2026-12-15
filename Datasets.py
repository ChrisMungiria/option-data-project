# This file handles loading the datasets for the application

import math
import pathlib
import random

import tensorflow as tf


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def get_dataset(
    data_dir,
    image_size,
    batch_size,
    train_size=0.7,
    validation_size=0.1,
    test_size=0.2,
    seed=42,
    task="multiclass",
):
    """Return class-stratified datasets, class names, and train label counts."""
    if task not in {"multiclass", "binary"}:
        raise ValueError("task must be 'multiclass' or 'binary'")
    split_sizes = (train_size, validation_size, test_size)
    if any(size <= 0 or size >= 1 for size in split_sizes):
        raise ValueError("Each split size must be greater than 0 and less than 1")
    if not math.isclose(sum(split_sizes), 1.0, rel_tol=0, abs_tol=1e-9):
        raise ValueError("Split sizes must sum to 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    data_dir = pathlib.Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    class_dirs = sorted(path for path in data_dir.iterdir() if path.is_dir())
    if not class_dirs:
        raise ValueError(f"No class directories found in {data_dir}")
    if task == "binary" and not any(path.name == "photo" for path in class_dirs):
        raise ValueError("Binary classification requires a 'photo' directory")

    rng = random.Random(seed)
    split_samples = [[], [], []]
    class_names = (
        [path.name for path in class_dirs]
        if task == "multiclass"
        else ["not_photo", "photo"]
    )
    for class_index, class_dir in enumerate(class_dirs):
        label = (
            class_index
            if task == "multiclass"
            else int(class_dir.name == "photo")
        )
        images = sorted(
            path
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if len(images) < 3:
            raise ValueError(
                f"Expected at least three images in class '{class_dir.name}'"
            )

        rng.shuffle(images)
        train_count = int(len(images) * train_size)
        validation_count = int(len(images) * validation_size)
        test_count = len(images) - train_count - validation_count
        if min(train_count, validation_count, test_count) < 1:
            raise ValueError(
                f"Class '{class_dir.name}' does not have enough images for all splits"
            )

        train_end = train_count
        validation_end = train_end + validation_count
        class_splits = (
            images[:train_end],
            images[train_end:validation_end],
            images[validation_end:],
        )
        for split, paths in zip(split_samples, class_splits):
            split.extend((str(path), label) for path in paths)

    def make_dataset(samples, shuffle=False):
        paths, labels = zip(*samples)
        dataset = tf.data.Dataset.from_tensor_slices((list(paths), list(labels)))
        if shuffle:
            dataset = dataset.shuffle(
                buffer_size=len(samples),
                seed=seed,
                reshuffle_each_iteration=True,
            )

        def load_image(path, label):
            image = tf.io.decode_image(
                tf.io.read_file(path),
                channels=3,
                expand_animations=False,
            )
            image.set_shape([None, None, 3])
            return tf.image.resize(image, image_size), label

        return (
            dataset
            .map(load_image, num_parallel_calls=2)
            .batch(batch_size)
            .prefetch(1)
        )

    train_set, validation_set, test_set = (
        make_dataset(samples, shuffle=index == 0)
        for index, samples in enumerate(split_samples)
    )
    train_class_counts = {
        class_name: sum(
            1
            for _, label in split_samples[0]
            if label == class_index
        )
        for class_index, class_name in enumerate(class_names)
    }
    return train_set, validation_set, test_set, class_names, train_class_counts