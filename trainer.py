# This file is responsible for training the defined models inside Models.py

import tensorflow as tf
import matplotlib.pyplot as plt
import os

from im_utils import plot_history_accuracy, plot_history_loss

def train_model(model, train_set, validation_set, epochs=10):

    # Define the TensorBoard callback
    tensorboard_callback = tf.keras.callbacks.TensorBoard(
        log_dir="./logs",
        histogram_freq=0,
        update_freq="epoch",
    )

    history = model.fit(
        train_set,
        validation_data=validation_set,
        epochs=epochs,
        callbacks=[tensorboard_callback],
        verbose=True
    )

    plot_history_accuracy(history)
    plot_history_loss(history)
    model.save(os.path.join('./results',"trained_model.keras"))