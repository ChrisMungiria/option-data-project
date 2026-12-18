import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from tensorflow_utils import create_callbacks


def train_model(model, train_data, val_data, epochs=30, class_weight=None, model_name="model", patience=6):
    callbacks, _, _ = create_callbacks(model_name=model_name, patience=patience)
    return model.fit(
        train_data,
        validation_data=val_data,
        epochs=epochs,
        class_weight=class_weight,
        callbacks=callbacks,
        shuffle=False,
        verbose=1,
    )


def evaluate_model(model, dataset, class_names=("non_photo", "photo"), threshold=0.5):
    y_true, raw_preds = [], []
    for x_batch, y_batch in dataset:
        preds = model.predict(x_batch, verbose=0)
        y_true.extend(y_batch.numpy().astype(int).ravel())
        raw_preds.append(preds)

    y_true = np.array(y_true)
    probs = np.vstack(raw_preds)
    is_binary = len(class_names) == 2 and (probs.ndim == 1 or probs.shape[-1] == 1)

    if is_binary:
        p1 = probs.ravel()
        y_pred = (p1 >= threshold).astype(int)
        auc = float(roc_auc_score(y_true, p1)) if len(np.unique(y_true)) > 1 else np.nan
    else:
        y_pred = np.argmax(probs, axis=-1)
        try:
            auc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
        except ValueError:
            auc = np.nan

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_score": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "auc": auc,
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "report": classification_report(y_true, y_pred, target_names=list(class_names), zero_division=0),
    }