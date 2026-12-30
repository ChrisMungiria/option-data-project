"""Run the first-deliverable model, task, and class-weight comparisons."""

import argparse
import csv
import gc
import json
import pathlib
import time

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

import Models
from Datasets import get_dataset


ROOT_DIR = pathlib.Path(__file__).parent
RESULTS_DIR = ROOT_DIR / "results" / "experiments"
LOGS_DIR = ROOT_DIR / "logs" / "experiments"
SEED = 42

SUMMARY_FIELDS = [
    "run",
    "architecture",
    "task",
    "class_weighting",
    "classes",
    "class_weights",
    "parameters",
    "epochs_run",
    "best_epoch",
    "training_seconds",
    "test_loss",
    "test_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "per_class_metrics",
]
COMPARISON_FIELDS = [
    "architecture",
    "task",
    "class_weighting",
    "test_loss",
    "test_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "parameters",
    "epochs_run",
    "best_epoch",
    "training_seconds",
]
ARCHITECTURES = ("custom_cnn", "resnet18", "mobilenetv2")
ARCHITECTURE_LABELS = {
    "custom_cnn": "Custom CNN",
    "resnet18": "ResNet-18 inspired",
    "mobilenetv2": "MobileNetV2",
}
TASKS = ("multiclass", "binary")
WEIGHTING_OPTIONS = (False, True)


def _class_weights(class_names, counts):
    total = sum(counts.values())
    return {
        index: total / (len(class_names) * counts[class_name])
        for index, class_name in enumerate(class_names)
    }


def _test_metrics(model, test_set, class_names):
    evaluation = model.evaluate(test_set, verbose=0, return_dict=True)
    probabilities = model.predict(test_set, verbose=0)
    predictions = (
        (probabilities[:, 0] >= 0.5).astype(np.int32)
        if probabilities.shape[-1] == 1
        else np.argmax(probabilities, axis=1)
    )
    labels = np.concatenate([labels.numpy() for _, labels in test_set])
    confusion = tf.math.confusion_matrix(
        labels,
        predictions,
        num_classes=len(class_names),
    ).numpy()

    per_class = {}
    for index, class_name in enumerate(class_names):
        true_positive = int(confusion[index, index])
        predicted_count = int(confusion[:, index].sum())
        support = int(confusion[index, :].sum())
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        per_class[class_name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    return {
        **evaluation,
        "macro_precision": float(np.mean([item["precision"] for item in per_class.values()])),
        "macro_recall": float(np.mean([item["recall"] for item in per_class.values()])),
        "macro_f1": float(np.mean([item["f1"] for item in per_class.values()])),
        "per_class_metrics": per_class,
    }


def _save_run_artifacts(run_dir, model, history, metrics):
    run_dir.mkdir(parents=True, exist_ok=True)
    model.save(run_dir / "model.keras")

    metric_names = list(history.history)
    with (run_dir / "history.csv").open("w", newline="") as history_file:
        writer = csv.writer(history_file)
        writer.writerow(["epoch", *metric_names])
        for epoch, values in enumerate(zip(*(history.history[name] for name in metric_names)), 1):
            writer.writerow([epoch, *values])

    for metric, title, filename in (
        ("accuracy", "Accuracy", "accuracy.png"),
        ("loss", "Loss", "loss.png"),
    ):
        figure, axis = plt.subplots()
        axis.plot(history.history[metric], label=f"Training {metric}")
        axis.plot(history.history[f"val_{metric}"], label=f"Validation {metric}")
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.set_ylabel(title)
        axis.legend()
        figure.savefig(run_dir / filename, bbox_inches="tight")
        plt.close(figure)

    with (run_dir / "test_metrics.json").open("w") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)


def _build_model(architecture, num_classes, input_shape, task):
    builders = {
        "custom_cnn": Models.build_basic_cnn_model,
        "resnet18": Models.build_resnet18,
        "mobilenetv2": Models.build_mobilenetv2_model,
    }
    return builders[architecture](
        num_classes=num_classes,
        input_shape=input_shape,
        task=task,
    )


def _write_comparison_tables(summary_path):
    """Write a complete configuration matrix, filling rows as runs finish."""
    results_by_run = {}
    if summary_path.exists():
        with summary_path.open(newline="") as summary_file:
            for result in csv.DictReader(summary_file):
                results_by_run[result["run"]] = result

    rows = []
    for architecture in ARCHITECTURES:
        for task in TASKS:
            for use_weights in WEIGHTING_OPTIONS:
                run_name = (
                    f"{architecture}_{task}_"
                    f"{'class_weighted' if use_weights else 'unweighted'}"
                )
                result = results_by_run.get(run_name, {})
                row = {
                    "architecture": architecture,
                    "task": task,
                    "class_weighting": "yes" if use_weights else "no",
                }
                row.update({field: result.get(field, "") for field in COMPARISON_FIELDS[3:]})
                rows.append(row)

    comparison_csv = summary_path.with_name("comparison_table.csv")
    with comparison_csv.open("w", newline="") as comparison_file:
        writer = csv.DictWriter(comparison_file, fieldnames=COMPARISON_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    comparison_md = summary_path.with_name("comparison_table.md")
    headers = [
        "Model", "Task", "Weighted", "Test loss", "Test accuracy",
        "Macro precision", "Macro recall", "Macro F1", "Parameters",
        "Epochs", "Best epoch", "Training seconds",
    ]
    lines = [
        "# Experiment comparison",
        "",
        "Blank metric cells mean that configuration has not completed yet.",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        values = [
            ARCHITECTURE_LABELS[row["architecture"]],
            row["task"], row["class_weighting"],
            *[row[field] for field in COMPARISON_FIELDS[3:]],
        ]
        display = ["—" if value == "" else str(value) for value in values]
        lines.append("| " + " | ".join(display) + " |")
    comparison_md.write_text("\n".join(lines) + "\n")


def run_experiments(epochs=10, batch_size=8, image_size=(128, 128)):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS_DIR / "summary.csv"

    _write_comparison_tables(summary_path)

    with summary_path.open("w", newline="") as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        summary_file.flush()
        _write_comparison_tables(summary_path)

        for task in TASKS:
            for architecture in ARCHITECTURES:
                for use_weights in WEIGHTING_OPTIONS:
                    run_name = (
                        f"{architecture}_{task}_"
                        f"{'class_weighted' if use_weights else 'unweighted'}"
                    )
                    run_dir = RESULTS_DIR / run_name
                    log_dir = LOGS_DIR / run_name
                    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

                    tf.keras.backend.clear_session()
                    tf.keras.utils.set_random_seed(SEED)
                    train_set, validation_set, test_set, class_names, counts = get_dataset(
                        ROOT_DIR / "data",
                        image_size,
                        batch_size,
                        seed=SEED,
                        task=task,
                    )

                    class_weight = _class_weights(class_names, counts) if use_weights else None
                    model = _build_model(
                        architecture,
                        num_classes=len(class_names),
                        input_shape=(*image_size, 3),
                        task=task,
                    )

                    callbacks = [
                        tf.keras.callbacks.TensorBoard(
                            log_dir=str(log_dir),
                            histogram_freq=0,
                            update_freq="epoch",
                        ),
                        tf.keras.callbacks.ReduceLROnPlateau(
                            monitor="val_loss",
                            factor=0.5,
                            patience=2,
                            min_lr=1e-6,
                        ),
                        tf.keras.callbacks.EarlyStopping(
                            monitor="val_loss",
                            patience=3,
                            restore_best_weights=True,
                        ),
                        tf.keras.callbacks.ModelCheckpoint(
                            filepath=str(run_dir / "checkpoints" / "best_model.keras"),
                            monitor="val_loss",
                            save_best_only=True,
                            save_weights_only=False,
                        ),
                    ]

                    print(f"\nRunning {run_name}; class counts: {counts}")
                    started = time.perf_counter()
                    history = model.fit(
                        train_set,
                        validation_data=validation_set,
                        epochs=epochs,
                        class_weight=class_weight,
                        callbacks=callbacks,
                    )
                    training_seconds = time.perf_counter() - started

                    metrics = _test_metrics(model, test_set, class_names)
                    _save_run_artifacts(run_dir, model, history, metrics)
                    row = {
                        "run": run_name,
                        "architecture": architecture,
                        "task": task,
                        "class_weighting": use_weights,
                        "classes": json.dumps(class_names),
                        "class_weights": json.dumps(class_weight),
                        "parameters": model.count_params(),
                        "epochs_run": len(history.history["loss"]),
                        "best_epoch": int(np.argmin(history.history["val_loss"])) + 1,
                        "training_seconds": round(training_seconds, 2),
                        "test_loss": metrics["loss"],
                        "test_accuracy": metrics["accuracy"],
                        "macro_precision": metrics["macro_precision"],
                        "macro_recall": metrics["macro_recall"],
                        "macro_f1": metrics["macro_f1"],
                        "per_class_metrics": json.dumps(metrics["per_class_metrics"]),
                    }
                    writer.writerow(row)
                    summary_file.flush()
                    _write_comparison_tables(summary_path)
                    print(
                        f"Test accuracy={metrics['accuracy']:.4f}, "
                        f"macro-F1={metrics['macro_f1']:.4f}; "
                        f"saved to {run_dir}"
                    )

                    del model, train_set, validation_set, test_set, history
                    gc.collect()

    print(f"\nExperiment summary saved to {summary_path}")
    print(f"Comparison tables saved to {RESULTS_DIR / 'comparison_table.csv'} and .md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=128)
    args = parser.parse_args()
    run_experiments(
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=(args.image_size, args.image_size),
    )


if __name__ == "__main__":
    main()
