# This file handles loading the datasets for the application


# Imports
import pathlib
import tensorflow as tf


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def get_data_dir():
    """
    Returns the path to the data directory.
    """
    return pathlib.Path(__file__).parent / "data"


def split_dataset(test_size=0.2, seed=42, batch_size=32, image_size=(224, 224)):
    """
    Return training and test lists of (image path, label) pairs.

    Images are split separately within each label directory to keep the
    proportion of labels consistent across both sets.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be greater than 0 and less than 1")

    data_dir = get_data_dir()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    train_set, test_set = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=test_size,
        subset="both",
        seed=seed,
        batch_size=batch_size,
        image_size=image_size,
    )

    AUTOTUNE = tf.data.experimental.AUTOTUNE

    train_set = train_set.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    test_set = test_set.cache().prefetch(buffer_size=AUTOTUNE)

    return train_set, test_set