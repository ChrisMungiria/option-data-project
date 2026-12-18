# This file handles loading the datasets for the application


# Imports
import hashlib
import pathlib

import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.model_selection import train_test_split


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Image formats TensorFlow can decode (checked on the file content, not the extension)
TF_FORMATS = {"JPEG", "PNG", "GIF", "BMP"}

# Path to the dataset folder (one sub-folder per category). Change it here.
DATA_DIR = r"C:\Users\yessi\OneDrive\Bureau\Datascience_ceci5thyear\leyenda-data"

# Name of the folder that contains the photos (positive class of Livrable 1)
PHOTO_CLASS = "photo"


def get_data_dir():
    """
    Returns the path to the data directory (set DATA_DIR at the top of this file).
    """
    return pathlib.Path(DATA_DIR)


def get_results_dir():
    """
    Returns the path to the results directory (created if missing).
    """
    results_dir = pathlib.Path(__file__).parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir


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

    return train_set, test_set


# ---------------------------------------------------------------------------
# Livrable 1 - binary classification (photo vs. other)
# ---------------------------------------------------------------------------

def scan_dataset(data_dir=None, cache_path=None, refresh=False):
    """
    Checks every file of the dataset once and returns an inventory.

    Each file is opened with Pillow to detect corrupt or unsupported images,
    which would otherwise crash a training run. The result is cached to
    `results/scan.csv`, so the scan only runs once.

    Parameters:
    data_dir (Path): Dataset folder (one sub-folder per category). Defaults to get_data_dir().
    cache_path (Path): Where to store the inventory. Defaults to results/scan.csv.
    refresh (bool): Force a new scan even if the cache exists.

    Returns:
    DataFrame: columns path, source, ok, format, mode, width, height.
    """
    data_dir = pathlib.Path(data_dir) if data_dir else get_data_dir()
    cache_path = pathlib.Path(cache_path) if cache_path else get_results_dir() / "scan.csv"

    if cache_path.exists() and not refresh:
        print(f"Loaded cached scan: {cache_path}")
        return pd.read_csv(cache_path)

    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    rows = []
    class_dirs = sorted(path for path in data_dir.iterdir() if path.is_dir())
    for class_dir in class_dirs:
        files = [path for path in class_dir.rglob("*") if path.is_file()]
        for index, path in enumerate(files):
            row = {"path": str(path), "source": class_dir.name, "ok": False,
                   "format": None, "mode": None, "width": None, "height": None}
            try:
                with Image.open(path) as image:
                    row.update(format=image.format, mode=image.mode,
                               width=image.size[0], height=image.size[1])
                    image.verify()  # detects truncated / corrupt files
                row["ok"] = row["format"] in TF_FORMATS
            except Exception:
                pass
            rows.append(row)
            if (index + 1) % 5000 == 0:
                print(f"  {class_dir.name}: {index + 1}/{len(files)}")
        print(f"{class_dir.name}: {len(files)} files scanned")

    scan = pd.DataFrame(rows)
    scan.to_csv(cache_path, index=False)
    return scan


def summarize_scan(scan):
    """
    Returns a per-category summary of the scan (files, usable, rejected, median size).
    """
    return (scan.groupby("source")
                .agg(files=("path", "size"), usable=("ok", "sum"),
                     median_width=("width", "median"), median_height=("height", "median"))
                .assign(rejected=lambda d: d.files - d.usable))


def clean_scan(scan, min_side=32):
    """
    Keeps only the images worth training on. Removes, in this order:
    1. unreadable or unsupported files (ok = False),
    2. images whose smallest side is under min_side pixels (icons, separators...),
    3. exact copies (same file content), which could otherwise end up in both
       the training and the test set and make the test score too optimistic.

    Returns:
    tuple: (cleaned scan, DataFrame with the number of files removed per category)
    """
    usable = scan[scan["ok"]]
    large = usable[usable[["width", "height"]].min(axis=1) >= min_side]

    # Two identical files have the same size, so only those candidates are hashed
    sizes = large["path"].map(lambda path: pathlib.Path(path).stat().st_size)
    candidates = large.loc[sizes.duplicated(keep=False), "path"]
    hashes = candidates.map(lambda path: hashlib.md5(pathlib.Path(path).read_bytes()).hexdigest())
    clean = large.drop(index=hashes[hashes.duplicated()].index)

    def count(frame):
        return frame["source"].value_counts()

    report = pd.DataFrame({"files": count(scan),
                           "unreadable": count(scan).sub(count(usable), fill_value=0),
                           "too_small": count(usable).sub(count(large), fill_value=0),
                           "duplicates": count(large).sub(count(clean), fill_value=0),
                           "kept": count(clean)}).fillna(0).astype(int)
    return clean.reset_index(drop=True), report


def build_binary_frame(scan, photo_class=PHOTO_CLASS, max_per_class=None, seed=42):
    """
    Keeps the usable images and adds the binary label (1 = photo, 0 = other).

    Parameters:
    scan (DataFrame): Output of scan_dataset.
    photo_class (str): Name of the folder containing the photos.
    max_per_class (int): Optional cap per category, for quick experiments.
    seed (int): Random seed for the sampling.

    Returns:
    DataFrame: columns path, source, label.
    """
    sources = sorted(scan["source"].unique())
    if photo_class not in sources:
        raise ValueError(f"Photo folder '{photo_class}' not found. Folders: {sources}")

    frame = scan[scan["ok"]][["path", "source"]].copy()
    if max_per_class:
        frame = pd.concat(
            group.sample(min(len(group), max_per_class), random_state=seed)
            for _, group in frame.groupby("source"))
    frame["label"] = (frame["source"] == photo_class).astype(int)
    return frame.reset_index(drop=True)


def split_binary(frame, val_size=0.15, test_size=0.15, seed=42):
    """
    Splits the images into train / validation / test sets.

    The split is stratified on the source category, so every category keeps
    the same proportion in each set (e.g. paintings are present in all three).

    Returns:
    tuple: (train_frame, val_frame, test_frame)
    """
    if not 0 < val_size + test_size < 1:
        raise ValueError("val_size + test_size must be between 0 and 1")

    train_frame, rest = train_test_split(
        frame, test_size=val_size + test_size, stratify=frame["source"], random_state=seed)
    val_frame, test_frame = train_test_split(
        rest, test_size=test_size / (val_size + test_size), stratify=rest["source"], random_state=seed)
    return train_frame, val_frame, test_frame


def load_image(path, label, image_size=(224, 224)):
    """
    Reads, decodes and resizes one image. Grayscale and RGBA images are converted to 3 channels.
    Pixel values stay in [0, 255]: normalisation is done inside the models.
    """
    raw = tf.io.read_file(path)
    image = tf.io.decode_image(raw, channels=3, expand_animations=False)
    image = tf.image.resize(image, image_size)
    return image, label


def make_tf_dataset(frame, image_size=(224, 224), batch_size=32, shuffle=False, seed=42):
    """
    Builds a tf.data pipeline that streams the images from disk batch by batch,
    so the full dataset never has to fit in RAM.

    Parameters:
    frame (DataFrame): Must contain the columns path and label.
    shuffle (bool): Shuffle at each epoch (training set only).

    Returns:
    tf.data.Dataset of (image batch, label batch).
    """
    dataset = tf.data.Dataset.from_tensor_slices(
        (frame["path"].values, frame["label"].values.astype("float32")))
    if shuffle:
        dataset = dataset.shuffle(len(frame), seed=seed, reshuffle_each_iteration=True)
    dataset = dataset.map(lambda path, label: load_image(path, label, image_size),
                          num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.ignore_errors()  # safety net if a bad file slipped through the scan
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def compute_class_weights(frame):
    """
    Class weights inversely proportional to class frequency: w_c = N / (K * N_c),
    with K the number of classes (2 for photo vs. other).
    Compensates for categories that have fewer images than the others.
    """
    counts = frame["label"].value_counts().sort_index()
    return {int(label): len(frame) / (len(counts) * int(count)) for label, count in counts.items()}
