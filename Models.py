import tensorflow as tf
from tensorflow.keras import layers, models, regularizers


def _augmentation():
    return models.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.1),
        ],
        name="data_augmentation",
    )


def build_model(input_shape=(224, 224, 3), num_classes=2, architecture="custom_cnn", learning_rate=None):
    arch = architecture.lower()
    inputs = layers.Input(shape=input_shape)
    x = _augmentation()(inputs)

    if arch == "custom_cnn":
        x = layers.Rescaling(1.0 / 255.0)(x)
        for filters, drop in [(32, 0.2), (64, 0.2), (128, 0.25), (256, 0.3)]:
            x = layers.Conv2D(filters, (3, 3), padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
            x = layers.MaxPooling2D((2, 2))(x)
            x = layers.Dropout(drop)(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x)
        x = layers.Dropout(0.5)(x)
        lr = learning_rate if learning_rate is not None else 1e-3

    elif arch == "mobilenetv2":
        x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
        base = tf.keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_shape=input_shape)
        base.trainable = False
        x = base(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x)
        x = layers.Dropout(0.4)(x)
        lr = learning_rate if learning_rate is not None else 1e-4

    else:
        raise ValueError(f"Unsupported architecture: {architecture}")

    if num_classes == 2:
        outputs = layers.Dense(1, activation="sigmoid")(x)
        loss = tf.keras.losses.BinaryCrossentropy()
        metrics = [tf.keras.metrics.BinaryAccuracy(name="accuracy")]
    else:
        outputs = layers.Dense(num_classes, activation="softmax")(x)
        loss = tf.keras.losses.SparseCategoricalCrossentropy()
        metrics = [tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")]

    model = models.Model(inputs, outputs, name=f"{arch}_{num_classes}cls")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr), loss=loss, metrics=metrics)
    return model