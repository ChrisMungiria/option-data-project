# This file is responsible for training the defined models inside Models.py
# and evaluating them

import time

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (classification_report, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)

from Models import unfreeze_top_layers


def train_model(model, train_data, val_data, epochs=10, class_weight=None, callbacks=None, verbose=2):
    """
    Trains the given model using the provided training and validation data.

    Parameters:
    model: The model to be trained.
    train_data: The training dataset.
    val_data: The validation dataset.
    epochs (int): Number of epochs to train the model.
    class_weight (dict): Optional class weights, e.g. from Datasets.compute_class_weights.
    callbacks (list): Optional Keras callbacks (early stopping...).

    Returns:
    history: A history object containing training metrics.
    """
    print(f"Training model for {epochs} epochs...")
    start = time.time()
    history = model.fit(train_data, validation_data=val_data, epochs=epochs,
                        class_weight=class_weight, callbacks=callbacks or [], verbose=verbose)
    print(f"Training time: {(time.time() - start) / 60:.1f} min")
    return history


def get_callbacks(patience=5, reduce_lr=True):
    """
    Early stopping on the validation loss (restores the best weights),
    plus an optional learning-rate decay when the validation loss stalls.
    """
    callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                                  restore_best_weights=True)]
    if reduce_lr:
        callbacks.append(tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                              patience=2, min_lr=1e-6))
    return callbacks


def merge_histories(*histories):
    """
    Concatenates several Keras histories (e.g. the two phases of transfer learning) into one dict.
    """
    dicts = [getattr(h, "history", h) for h in histories]
    keys = [k for k in dicts[0] if all(k in d for d in dicts)]
    return {k: sum((list(d[k]) for d in dicts), []) for k in keys}


def train_transfer_model(model, base, train_data, val_data, epochs_head=10, epochs_finetune=10,
                         class_weight=None, n_unfreeze=30):
    """
    Two-phase training for the transfer model:
    1. feature extraction (frozen base, lr 1e-3),
    2. fine-tuning of the last n_unfreeze layers (lr 1e-5).

    Returns:
    tuple: (merged history dict, epoch at which fine-tuning starts)
    """
    history_head = train_model(model, train_data, val_data, epochs=epochs_head,
                               class_weight=class_weight, callbacks=get_callbacks(3, reduce_lr=False))
    unfreeze_top_layers(model, base, n_layers=n_unfreeze, learning_rate=1e-5)
    history_finetune = train_model(model, train_data, val_data, epochs=epochs_finetune,
                                   class_weight=class_weight, callbacks=get_callbacks(3, reduce_lr=False))
    finetune_start = len(history_head.history["loss"]) + 1
    return merge_histories(history_head, history_finetune), finetune_start


def best_epoch_summary(history):
    """
    Returns the scores at the epoch with the lowest validation loss.
    """
    h = getattr(history, "history", history)
    best = int(np.argmin(h["val_loss"]))
    return {"best_epoch": best + 1, "train_loss": h["loss"][best], "val_loss": h["val_loss"][best],
            "train_accuracy": h["accuracy"][best], "val_accuracy": h["val_accuracy"][best],
            "gap_accuracy": h["accuracy"][best] - h["val_accuracy"][best]}


def compare_models(models, val_data):
    """
    Evaluates several models on the validation set and returns a comparison table.

    Parameters:
    models (dict): {name: model}

    Returns:
    DataFrame: loss, accuracy, precision, recall, f1, auc, parameters for each model.
    """
    rows = {}
    for name, model in models.items():
        scores = model.evaluate(val_data, verbose=0, return_dict=True)
        p, r = scores["precision"], scores["recall"]
        scores["f1"] = 2 * p * r / (p + r) if p + r else 0.0
        scores["parameters"] = model.count_params()
        rows[name] = scores
    return pd.DataFrame(rows).T[["loss", "accuracy", "precision", "recall", "f1", "auc", "parameters"]]


def predict_frame(model, frame, dataset, threshold=0.5):
    """
    Predicts a (non-shuffled) dataset and returns the frame with prob, pred and error columns.
    """
    prob = model.predict(dataset, verbose=0).ravel()
    if len(prob) != len(frame):
        raise ValueError("Some images failed to decode: re-run Datasets.scan_dataset(refresh=True)")
    results = frame.copy()
    results["prob"] = prob
    results["pred"] = (prob >= threshold).astype(int)
    results["error"] = results["pred"] != results["label"]
    return results


def classification_summary(results):
    """
    Prints the classification report and ROC-AUC, returns the confusion matrix.
    """
    print(classification_report(results["label"], results["pred"], target_names=["other", "photo"],
                                digits=4, zero_division=0))
    if results["label"].nunique() == 2:
        print("ROC-AUC:", round(roc_auc_score(results["label"], results["prob"]), 4))
    return confusion_matrix(results["label"], results["pred"], labels=[0, 1])


def errors_by_source(results):
    """
    Error rate per source category (e.g. share of paintings mistaken for photos).
    """
    return (results.groupby("source")
                   .agg(images=("error", "size"), errors=("error", "sum"),
                        error_rate=("error", "mean"), mean_prob_photo=("prob", "mean"))
                   .sort_values("error_rate", ascending=False))


def threshold_table(results, thresholds=np.arange(0.1, 0.95, 0.1)):
    """
    Precision / recall / F1 of the photo class for several decision thresholds.
    """
    rows = []
    for t in thresholds:
        p, r, f, _ = precision_recall_fscore_support(results["label"], (results["prob"] >= t).astype(int),
                                                     average="binary", zero_division=0)
        rows.append({"threshold": round(float(t), 2), "precision": p, "recall": r, "f1": f})
    return pd.DataFrame(rows)
