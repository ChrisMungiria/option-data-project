import pathlib
import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _scan_files(data_dir, strategy="binary", photo_folder_name="photo"):
    data_path = pathlib.Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_path.resolve()}")

    subfolders = sorted([p for p in data_path.iterdir() if p.is_dir()])
    folder_to_idx = {p.name.lower(): i for i, p in enumerate(subfolders)}
    target_photo = photo_folder_name.lower()

    file_paths, labels, strata = [], [], []
    for sub in subfolders:
        key = sub.name.lower()
        label = 1 if (strategy == "binary" and key == target_photo) else (0 if strategy == "binary" else folder_to_idx[key])
        for root, _, filenames in os.walk(sub):
            for filename in filenames:
                if os.path.splitext(filename)[1].lower() in VALID_EXTENSIONS:
                    file_paths.append(os.path.join(root, filename))
                    labels.append(label)
                    strata.append(key)

    if not file_paths:
        raise ValueError(f"No valid images found in {data_path.resolve()}")

    class_names = ["non_photo", "photo"] if strategy == "binary" else [p.name for p in subfolders]
    return np.array(file_paths), np.array(labels, dtype=np.int32), np.array(strata), class_names


def _decode_and_resize(file_path, label, image_size):
    img_bytes = tf.io.read_file(file_path)
    img = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, image_size)
    return tf.cast(img, tf.float32), tf.cast(label, tf.float32)


def _build_ds(paths, labels, image_size, batch_size, shuffle=False, seed=42):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(paths), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(lambda p, y: _decode_and_resize(p, y, image_size), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.ignore_errors()
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def get_datasets(
    data_dir="data",
    strategy="binary",
    photo_folder_name="photo",
    image_size=(224, 224),
    batch_size=32,
    val_ratio=0.15,
    test_ratio=0.15,
    seed=42,
    max_samples_per_class=None,
):
    paths, labels, strata, class_names = _scan_files(data_dir, strategy=strategy, photo_folder_name=photo_folder_name)
    if max_samples_per_class is not None:
        if max_samples_per_class < 1:
            raise ValueError("max_samples_per_class must be a positive integer")
        rng = np.random.default_rng(seed)
        selected = []
        for label in np.unique(labels):
            indices = np.flatnonzero(labels == label)
            if len(indices) > max_samples_per_class:
                indices = rng.choice(indices, size=max_samples_per_class, replace=False)
            selected.extend(indices)
        selected = np.asarray(selected)
        rng.shuffle(selected)
        paths, labels, strata = paths[selected], labels[selected], strata[selected]

    temp_ratio = val_ratio + test_ratio

    train_p, temp_p, y_train, y_temp, s_train, s_temp = train_test_split(
        paths, labels, strata, test_size=temp_ratio, stratify=strata, random_state=seed
    )
    val_p, test_p, y_val, y_test, _, _ = train_test_split(
        temp_p, y_temp, s_temp, test_size=(test_ratio / temp_ratio), stratify=s_temp, random_state=seed
    )

    return (
        _build_ds(train_p, y_train, image_size, batch_size, shuffle=True, seed=seed),
        _build_ds(val_p, y_val, image_size, batch_size, shuffle=False),
        _build_ds(test_p, y_test, image_size, batch_size, shuffle=False),
        class_names,
        y_train,
    )