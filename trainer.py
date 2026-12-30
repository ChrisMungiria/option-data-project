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

    # Early stopping callback to prevent overfitting
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1
    )

    # Checkpoint callback to save the best model during training
    best_model_callback = tf.keras.callbacks.ModelCheckpoint(
        filepath="./checkpoints/{model}/best_model.keras",
        monitor="val_loss",
        save_best_only=True,
        save_freq="epoch",
        verbose=1
    )

    # Checkpoint callback to save the model after every epoch
    checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
        filepath="./checkpoints/{model}/epoch_{epoch:02d}.keras",
        save_freq="epoch",
        verbose=1
    )

    history = model.fit(
        train_set,
        validation_data=validation_set,
        epochs=epochs,
        callbacks=[tensorboard_callback, early_stopping, best_model_callback, checkpoint_callback],
        verbose=True
    )

    plot_history_accuracy(history)
    plot_history_loss(history)
    model.save(os.path.join('./results',"trained_model.keras"))