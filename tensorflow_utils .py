# This file contains helper classes and functions for TensorFlow operations

import random

import numpy as np


def get_tensorflow_version():
    """
    Returns the version of TensorFlow being used.
    """
    import tensorflow as tf
    return tf.__version__


def get_devices():
    """
    Returns the list of GPUs visible to TensorFlow (empty list = CPU only).
    """
    import tensorflow as tf
    return tf.config.list_physical_devices("GPU")


def set_seed(seed=42):
    """
    Fixes the random seeds of Python, NumPy and TensorFlow for reproducible runs.
    """
    import tensorflow as tf
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
