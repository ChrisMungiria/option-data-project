# This file is responsible for defining the models used in the application

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers


def _classification_head(num_classes, task):
    if task not in {"binary", "multiclass"}:
        raise ValueError("task must be 'binary' or 'multiclass'")
    if task == "binary":
        return 1, "sigmoid", "binary_crossentropy"
    return num_classes, "softmax", "sparse_categorical_crossentropy"


def _compile_classifier(model, loss):
    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-4),
        loss=loss,
        metrics=["accuracy"],
    )


def build_basic_cnn_model(num_classes, input_shape, task="multiclass"):
    output_units, activation, loss = _classification_head(num_classes, task)
    regularizer = tf.keras.regularizers.l2(1e-4)

    model = models.Sequential(name="basic_cnn")

    model.add(layers.Input(shape=input_shape))
    model.add(layers.Rescaling(1.0 / 255))
    model.add(layers.Conv2D(32, (3, 3), activation="relu"))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Conv2D(64, (3, 3), activation="relu"))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Conv2D(128, (3, 3), activation="relu"))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.GlobalAveragePooling2D())
    model.add(layers.Dropout(0.4))
    model.add(layers.Dense(
                64,
                activation="relu",
                kernel_regularizer=regularizer,
            ))
    model.add(layers.Dropout(0.3))
    model.add(layers.Dense(output_units, activation=activation))
    _compile_classifier(model, loss)

    model.summary()

    return model

def build_resnet18(num_classes, input_shape, task="multiclass"):
    """
    Build a ResNet-18 inspired model

    # Architecture:
    1. Input (image_shape)
    2. Rescaling layer (1/255)
    3. Stem block - feature extraction (Conv2D + BatchNorm + ReLU + MaxPooling)   
    4. Residual blocks:
        - 56 x 56 x 64
        - 28 x 28 x 128
        - 14 x 14 x 256
        - 7 x 7 x 512
    5. Classification head (GlobalAveragePooling + Dense + Softmax)
    """

    output_units, activation, loss = _classification_head(num_classes, task)

    # 1. Input layer
    inputs = layers.Input(shape=input_shape)

    # 2. Rescaling layer
    x = layers.Rescaling(1.0 / 255)(inputs)

    # 3. Stem block
    x = layers.Conv2D(64, (7, 7), strides=(2, 2), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D((3, 3), strides=(2, 2), padding="same")(x)

    # 4. Residual blocks
    def residual_block(x, filters, strides=(1, 1)):
        shortcut = x

        # First convolutional layer
        x = layers.Conv2D(filters, (3, 3), strides=strides, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)

        # Second convolutional layer
        x = layers.Conv2D(filters, (3, 3), strides=(1, 1), padding="same")(x)
        x = layers.BatchNormalization()(x)

        # Adjust the shortcut if the number of filters or strides is different
        if strides != (1, 1) or shortcut.shape[-1] != filters:
            shortcut = layers.Conv2D(filters, (1, 1), strides=strides)(shortcut)
            shortcut = layers.BatchNormalization()(shortcut)

        # Add the shortcut to the output of the residual block
        x = layers.Add()([x, shortcut])
        x = layers.ReLU()(x)

        return x

    # Residual blocks configuration
    block_configs = [
        (64, 2),   # 56 x 56 x 64
        (128, 2),  # 28 x 28 x 128
        (256, 2),  # 14 x 14 x 256
        (512, 2),  # 7 x 7 x 512
    ]

    for filters, num_blocks in block_configs:
        for i in range(num_blocks):
            strides = (1, 1) if i > 0 else (2, 2)
            x = residual_block(x, filters, strides)

    # 5. Classification head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(output_units, activation=activation)(x)

    model = models.Model(inputs=inputs, outputs=x, name="resnet18")
    _compile_classifier(model, loss)
    return model


def build_mobilenetv2_model(
    num_classes, input_shape, weights="imagenet", task="multiclass"
):
    """Build a classifier using a frozen ImageNet-pretrained MobileNetV2 base."""
    output_units, activation, loss = _classification_head(num_classes, task)
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights=weights,
    )
    base_model.trainable = False

    model = models.Sequential(name="mobilenetv2_transfer")
    model.add(layers.Input(shape=input_shape))
    model.add(layers.Rescaling(1.0 / 127.5, offset=-1))
    model.add(base_model)
    model.add(layers.GlobalAveragePooling2D())
    model.add(layers.Dropout(0.3))
    model.add(layers.Dense(output_units, activation=activation))
    _compile_classifier(model, loss)
    model.summary()
    return model
