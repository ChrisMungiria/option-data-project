# This file is responsible for training the defined models inside Models.py
# and evaluating them

import time

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (classification_report, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)

from Datasets import compute_class_weights, make_tf_dataset
from Models import build_baseline_cnn, unfreeze_top_layers


def train_model(model, train_data, val_data, epochs=10, class_weight=None, callbacks=None, verbose=2,
                initial_epoch=0):
    """
    Trains the given model using the provided training and validation data.

    Parameters:
    model: The model to be trained.
    train_data: The training dataset.
    val_data: The validation dataset.
    epochs (int): Number of epochs to train the model.
    class_weight (dict): Optional class weights, e.g. from Datasets.compute_class_weights.
    callbacks (list): Optional Keras callbacks (early stopping...).
    initial_epoch (int): Number of the first epoch, when continuing a previous training.

    Returns:
    history: A history object containing training metrics.
    """
    print(f"Training model for {epochs} epochs...")
    start = time.time()
    history = model.fit(train_data, validation_data=val_data, epochs=initial_epoch + epochs,
                        initial_epoch=initial_epoch,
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


def get_tensorboard(log_dir):
    """
    Writes the loss and accuracy curves (train and validation) for TensorBoard.
    """
    return tf.keras.callbacks.TensorBoard(log_dir=str(log_dir), write_graph=False)


def merge_histories(*histories):
    """
    Concatenates several Keras histories (e.g. the two phases of transfer learning) into one dict.
    """
    dicts = [getattr(h, "history", h) for h in histories]
    keys = [k for k in dicts[0] if all(k in d for d in dicts)]
    return {k: sum((list(d[k]) for d in dicts), []) for k in keys}


def train_transfer_model(model, base, train_data, val_data, epochs_head=10, epochs_finetune=10,
                         class_weight=None, n_unfreeze=30, log_dir=None):
    """
    Two-phase training for the transfer model:
    1. feature extraction (frozen base, lr 1e-3),
    2. fine-tuning of the last n_unfreeze layers (lr 1e-5).

    log_dir (Path): Optional folder for the TensorBoard curves.

    Returns:
    tuple: (merged history dict, epoch at which fine-tuning starts)
    """
    def callbacks():
        return get_callbacks(3, reduce_lr=False) + ([get_tensorboard(log_dir)] if log_dir else [])

    history_head = train_model(model, train_data, val_data, epochs=epochs_head,
                               class_weight=class_weight, callbacks=callbacks())
    unfreeze_top_layers(model, base, n_layers=n_unfreeze, learning_rate=1e-5)
    history_finetune = train_model(model, train_data, val_data, epochs=epochs_finetune,
                                   class_weight=class_weight, callbacks=callbacks(),
                                   initial_epoch=len(history_head.history["loss"]))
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


def easy_to_hard_experiment(train_frame, val_frame, categories, photo_class, image_size=(224, 224),
                            batch_size=32, epochs=5, seed=42):
    """
    Trains the same simple CNN on "photo vs. one category", for each category in turn,
    to measure how hard each one is to tell apart from photos.

    Parameters:
    categories (list): Non-photo categories, from the (expected) easiest to the hardest.

    Returns:
    DataFrame: validation scores for each photo-vs-category problem.
    """
    rows = {}
    for category in categories:
        print(f"--- photo vs. {category}")
        tf.keras.utils.set_random_seed(seed)
        train_pair = train_frame[train_frame["source"].isin([photo_class, category])]
        val_pair = val_frame[val_frame["source"].isin([photo_class, category])]
        val_data = make_tf_dataset(val_pair, image_size, batch_size)
        model = build_baseline_cnn((*image_size, 3))
        train_model(model, make_tf_dataset(train_pair, image_size, batch_size, shuffle=True, seed=seed),
                    val_data, epochs=epochs, class_weight=compute_class_weights(train_pair),
                    callbacks=get_callbacks(patience=2, reduce_lr=False))
        rows[f"photo vs. {category}"] = compare_models({"cnn": model}, val_data).loc["cnn"]
    return pd.DataFrame(rows).T.drop(columns="parameters")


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
