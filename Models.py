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