# This file is responsible for defining the models used in the application

import tensorflow as tf
from tensorflow import keras

def build_model(num_classes, input_shape=(224, 224, 3)):
    """
    Builds and returns a simple neural network model.

    Parameters:
    input_shape (tuple): The shape of the input data.
    num_classes (int): The number of output classes.

    Returns:
    model: A compiled Keras model.
    """

    model = keras.Sequential()

    model.add(keras.layers.Rescaling(1./255, input_shape=input_shape))
    model.add(keras.layers.Conv2D(32, (3, 3), activation='relu'))
    model.add(keras.layers.MaxPooling2D((2, 2)))
    model.add(keras.layers.Conv2D(64, (3, 3), activation='relu'))
    model.add(keras.layers.MaxPooling2D((2, 2)))
    model.add(keras.layers.Conv2D(128, (3, 3), activation='relu'))
    model.add(keras.layers.MaxPooling2D((2, 2)))
    model.add(keras.layers.Flatten())
    model.add(keras.layers.Dense(128, activation='relu'))
    model.add(keras.layers.Dense(num_classes, activation='softmax'))

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    model.summary()  # Print the model summary to the console

    return model


# ---------------------------------------------------------------------------
# Livrable 1 - binary classification (photo vs. other)
# All models output one sigmoid unit: the probability that the image is a photo.
# They take raw images (pixels in [0, 255]); normalisation is inside the model.
# ---------------------------------------------------------------------------

def get_binary_metrics():
    """
    Returns the metrics tracked during training: accuracy, precision, recall and AUC of the photo class.
    """
    return [keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc")]


def compile_binary(model, learning_rate=1e-3):
    """
    Compiles a model with binary cross-entropy loss and the Adam optimizer.
    """
    model.compile(optimizer=keras.optimizers.Adam(learning_rate),
                  loss="binary_crossentropy",
                  metrics=get_binary_metrics())
    return model


def output_layer(num_classes=1):
    """
    Last layer of a classifier: one sigmoid unit (photo / not photo) if num_classes is 1,
    otherwise one softmax unit per class.
    """
    if num_classes == 1:
        return keras.layers.Dense(1, activation="sigmoid")
    return keras.layers.Dense(num_classes, activation="softmax")


def compile_classifier(model, learning_rate=1e-3):
    """
    Compiles a model with the loss that matches its output: binary cross-entropy for one
    sigmoid unit, categorical cross-entropy (integer labels) for a softmax.
    """
    if model.output_shape[-1] == 1:
        return compile_binary(model, learning_rate)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def build_baseline_cnn(input_shape=(224, 224, 3), num_classes=1):
    """
    Model 1 - baseline CNN trained from scratch, without any regularisation.

    3 convolution blocks (32/64/128 filters) + Flatten + Dense(128) + Dense(1, sigmoid).
    The Flatten layer creates a very large dense layer, so this model is expected
    to overfit: it is the reference point for the bias/variance analysis.

    Returns:
    model: A compiled Keras model.
    """
    model = keras.Sequential([
        keras.Input(input_shape),
        keras.layers.Rescaling(1. / 255),
        keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Flatten(),
        keras.layers.Dense(128, activation="relu"),
        output_layer(num_classes),
    ], name="baseline_cnn")
    return compile_classifier(model, learning_rate=1e-3)


def build_mlp(input_shape=(224, 224, 3), image_size=64, num_classes=1):
    """
    Comparison model - multi-layer perceptron (no convolution).

    The image is reduced to image_size x image_size, flattened into one vector and passed
    to fully connected layers. Flattening loses the neighbourhood of the pixels, which is
    what convolutions exploit. At full size, the first layer alone would be very large.

    Returns:
    model: A compiled Keras model.
    """
    model = keras.Sequential([
        keras.Input(input_shape),
        keras.layers.Resizing(image_size, image_size),
        keras.layers.Rescaling(1. / 255),
        keras.layers.Flatten(),
        keras.layers.Dense(256, activation="relu"),
        keras.layers.Dense(128, activation="relu"),
        output_layer(num_classes),
    ], name="mlp")
    return compile_classifier(model, learning_rate=1e-3)


def build_augmentation():
    """
    Data augmentation layers (only active during training).

    Flips, small rotations / zooms and moderate contrast changes. Augmentations that
    could change the class (strong blur, posterisation...) are deliberately avoided.
    """
    return keras.Sequential([
        keras.layers.RandomFlip("horizontal"),
        keras.layers.RandomRotation(0.05),
        keras.layers.RandomZoom(0.1),
        keras.layers.RandomContrast(0.1),
    ], name="augmentation")


def _conv_block(x, filters, regularizer):
    x = keras.layers.Conv2D(filters, (3, 3), padding="same", use_bias=False,
                            kernel_regularizer=regularizer)(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Activation("relu")(x)
    return keras.layers.MaxPooling2D((2, 2))(x)


def build_regularized_cnn(input_shape=(224, 224, 3), l2=1e-4, dropout=0.5):
    """
    Model 2 - regularized CNN.

    Same idea as the baseline, with: data augmentation, batch normalisation,
    L2 weight decay, Global Average Pooling instead of Flatten, and dropout.
    Early stopping is added at training time (see trainer.get_callbacks).

    Returns:
    model: A compiled Keras model.
    """
    regularizer = keras.regularizers.l2(l2)
    inputs = keras.Input(input_shape)
    x = build_augmentation()(inputs)
    x = keras.layers.Rescaling(1. / 255)(x)
    for filters in (32, 64, 128, 256):
        x = _conv_block(x, filters, regularizer)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(dropout)(x)
    x = keras.layers.Dense(128, activation="relu", kernel_regularizer=regularizer)(x)
    x = keras.layers.Dropout(dropout)(x)
    outputs = keras.layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inputs, outputs, name="regularized_cnn")
    return compile_binary(model, learning_rate=1e-3)


def build_transfer_model(input_shape=(224, 224, 3), weights="imagenet", dropout=0.3, num_classes=1):
    """
    Model 3 - transfer learning with MobileNetV2 pre-trained on ImageNet.

    The convolutional base is frozen (feature extractor) and only a small head is trained.
    Call unfreeze_top_layers afterwards for the fine-tuning phase.

    Returns:
    tuple: (compiled model, base model)
    """
    base = keras.applications.MobileNetV2(input_shape=input_shape, include_top=False, weights=weights)
    base.trainable = False

    inputs = keras.Input(input_shape)
    x = build_augmentation()(inputs)
    x = keras.applications.mobilenet_v2.preprocess_input(x)  # [0, 255] -> [-1, 1]
    x = base(x, training=False)  # BatchNorm of the base stays in inference mode
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(dropout)(x)
    outputs = output_layer(num_classes)(x)
    model = keras.Model(inputs, outputs, name="mobilenetv2_transfer")
    return compile_classifier(model, learning_rate=1e-3), base


def unfreeze_top_layers(model, base, n_layers=30, learning_rate=1e-5):
    """
    Fine-tuning: unfreezes the last n_layers of the base and recompiles
    with a small learning rate, so the pre-trained weights are only slightly adjusted.
    """
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    return compile_classifier(model, learning_rate=learning_rate)


def count_trainable_params(model):
    """
    Returns the number of trainable parameters of a model.
    """
    return int(sum(tf.size(weight).numpy() for weight in model.trainable_weights))
