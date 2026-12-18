import os
import datetime
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight


def get_tensorflow_version():
    return tf.__version__


def configure_gpu():
    gpus = tf.config.list_physical_devices("GPU")
    print(f"TensorFlow version: {tf.__version__}")
    print(f"Num GPUs Available: {len(gpus)}")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(f"GPU configuration warning: {e}")
    return gpus


def get_class_weights(y_train):
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight_dict = {int(cls): float(w) for cls, w in zip(classes, weights)}
    print(f"Computed class weights: {class_weight_dict}")
    return class_weight_dict


def create_callbacks(model_name, log_root="logs/fit", checkpoint_dir="checkpoints", patience=6):
    os.makedirs(log_root, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = os.path.join(log_root, f"{model_name}_{timestamp}")
    checkpoint_path = os.path.join(checkpoint_dir, f"{model_name}_best.keras")

    callbacks = [
        tf.keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=0,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]
    return callbacks, log_dir, checkpoint_path