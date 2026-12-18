import argparse
import os
import re
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf

from Datasets import get_datasets
from Models import build_model
from trainer import train_model, evaluate_model
from im_utils import (
    plot_history_accuracy,
    plot_history_loss,
    plot_confusion_matrix,
)
import tensorflow_utils as tfu

ARCHITECTURES = ["custom_cnn"]
STRATEGIES = ["binary"]
WEIGHT_MODES = ["unweighted"]
SUMMARY_COLUMNS = [
    "experiment",
    "architecture",
    "strategy",
    "weight_mode",
    "val_accuracy",
    "val_f1_macro",
    "val_auc",
    "model_path",
]


def _get_y_train_array(train_ds, strategy):
    ys = []
    for _, y_batch in train_ds:
        y_np = y_batch.numpy()
        if strategy == "multiclass" and y_np.ndim > 1 and y_np.shape[-1] > 1:
            y_np = np.argmax(y_np, axis=-1)
        ys.append(y_np.ravel())
    return np.concatenate(ys) if ys else np.array([])


def run_all(
    data_dir="data",
    image_size=(128, 128),
    batch_size=64,
    epochs=3,
    max_images_per_class=1000,
    results_root="results/experiments",
    architectures=ARCHITECTURES,
    strategies=STRATEGIES,
    weight_modes=WEIGHT_MODES,
):
    os.makedirs(results_root, exist_ok=True)
    tfu.configure_gpu()

    summary_rows = []

    for strategy in strategies:
        train_ds, val_ds, test_ds, class_names, y_train = get_datasets(
            data_dir=data_dir,
            strategy=strategy,
            image_size=image_size,
            batch_size=batch_size,
            max_samples_per_class=max_images_per_class,
        )
        if y_train is None:
            y_train = _get_y_train_array(train_ds, strategy)

        num_classes = len(class_names)
        balanced_weights = tfu.get_class_weights(y_train)

        for arch in architectures:
            for w_mode in weight_modes:
                exp_name = f"{arch}_{strategy}_{w_mode}"
                exp_dir = os.path.join(results_root, exp_name)
                os.makedirs(exp_dir, exist_ok=True)

                model = build_model(
                    input_shape=(image_size[0], image_size[1], 3),
                    num_classes=num_classes,
                    architecture=arch,
                )

                cw = balanced_weights if w_mode == "class_weighted" else None

                history = train_model(
                    model=model,
                    train_data=train_ds,
                    val_data=val_ds,
                    epochs=epochs,
                    class_weight=cw,
                    model_name=exp_name,
                )

                model_path = os.path.join(exp_dir, "trained_model.keras")
                model.save(model_path)

                plot_history_accuracy(history, model_name="model", save_dir=exp_dir)
                plot_history_loss(history, model_name="model", save_dir=exp_dir)

                val_metrics = evaluate_model(model, val_ds, class_names=class_names)
                plot_confusion_matrix(
                    val_metrics["confusion_matrix"],
                    class_names,
                    model_name="confusion",
                    save_dir=exp_dir,
                    filename="confusion_matrix.png",
                )

                summary_rows.append({
                    "experiment": exp_name,
                    "architecture": arch,
                    "strategy": strategy,
                    "weight_mode": w_mode,
                    "val_accuracy": round(val_metrics["accuracy"], 4),
                    "val_f1_macro": round(val_metrics["f1_score"], 4),
                    "val_auc": round(val_metrics.get("auc", np.nan), 4),
                    "model_path": model_path,
                })

                # Free GPU memory between runs
                tf.keras.backend.clear_session()

    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(results_root, "summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSaved summary to {summary_path}")
    print(summary_df.to_string(index=False))
    return summary_df


def _find_saved_model(results_root, model_path=None):
    if model_path:
        candidate = Path(model_path)
        if not candidate.is_file():
            raise FileNotFoundError(f"Saved model not found: {candidate.resolve()}")
        return candidate

    roots = [Path(results_root).parent, Path("checkpoints"), Path("weights")]
    candidates = []
    seen = set()
    for root_priority, root in enumerate(roots):
        if not root.is_dir():
            continue
        for candidate in root.rglob("*.keras"):
            resolved = candidate.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            try:
                modified = candidate.stat().st_mtime
            except OSError:
                continue
            candidates.append(
                (root_priority, candidate.name != "trained_model.keras", -modified, candidate)
            )

    if not candidates:
        raise FileNotFoundError(
            "No saved .keras model found in results/, checkpoints/, or weights/. "
            "Train a model first or pass --model-path."
        )
    return sorted(candidates, key=lambda item: item[:3])[0][-1]


def _experiment_metadata(model_path):
    path_text = str(model_path).lower().replace("\\", "/")
    match = re.search(r"(custom_cnn|mobilenetv2)_binary_(unweighted|class_weighted)", path_text)
    if match:
        architecture, weight_mode = match.groups()
    else:
        architecture = "mobilenetv2" if "mobilenetv2" in path_text else "custom_cnn"
        weight_mode = "class_weighted" if "class_weighted" in path_text else "unweighted"
    return {
        "experiment": f"{architecture}_binary_{weight_mode}",
        "architecture": architecture,
        "strategy": "binary",
        "weight_mode": weight_mode,
    }


def evaluate_saved_model(
    data_dir="data",
    batch_size=64,
    max_images_per_class=1000,
    results_root="results/experiments",
    model_path=None,
):
    tfu.configure_gpu()
    saved_model = _find_saved_model(results_root, model_path=model_path)
    model = tf.keras.models.load_model(saved_model)
    metadata = _experiment_metadata(saved_model)

    input_shape = model.input_shape
    if isinstance(input_shape, list) or len(input_shape) != 4 or input_shape[-1] != 3:
        raise ValueError(f"Expected a single RGB image input, got model input shape {input_shape}")
    image_size = (int(input_shape[1]), int(input_shape[2]))
    _, val_ds, _, class_names, _ = get_datasets(
        data_dir=data_dir,
        strategy="binary",
        image_size=image_size,
        batch_size=batch_size,
        max_samples_per_class=max_images_per_class,
    )
    val_metrics = evaluate_model(model, val_ds, class_names=class_names)

    exp_dir = os.path.join(results_root, metadata["experiment"])
    os.makedirs(exp_dir, exist_ok=True)
    model_output = os.path.join(exp_dir, "trained_model.keras")
    if saved_model.resolve() != Path(model_output).resolve():
        model.save(model_output)

    plot_confusion_matrix(
        val_metrics["confusion_matrix"],
        class_names,
        model_name="confusion",
        save_dir=exp_dir,
        filename="confusion_matrix.png",
    )
    summary = pd.DataFrame(
        [{
            **metadata,
            "val_accuracy": round(val_metrics["accuracy"], 4),
            "val_f1_macro": round(val_metrics["f1_score"], 4),
            "val_auc": round(val_metrics["auc"], 4),
            "model_path": model_output,
        }],
        columns=SUMMARY_COLUMNS,
    )
    summary_path = os.path.join(results_root, "summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"\nSaved evaluation summary to {summary_path}")
    print(summary.to_string(index=False))
    return summary


def parse_args():
    p = argparse.ArgumentParser(description="Run Livrable 1 experiment matrix.")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--image-size", type=int, default=128, help="Square input image size in pixels.")
    p.add_argument(
        "--max-images-per-class",
        type=int,
        default=1000,
        help="Limit each label to this many images for faster training/evaluation.",
    )
    p.add_argument("--architectures", nargs="+", default=ARCHITECTURES)
    p.add_argument("--strategies", nargs="+", default=STRATEGIES)
    p.add_argument("--weight-modes", nargs="+", default=WEIGHT_MODES)
    p.add_argument("--evaluate-only", action="store_true", help="Evaluate a saved .keras model without training.")
    p.add_argument("--model-path", help="Optional saved .keras model path for --evaluate-only.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.evaluate_only:
        evaluate_saved_model(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            max_images_per_class=args.max_images_per_class,
            model_path=args.model_path,
        )
    else:
        run_all(
            data_dir=args.data_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            image_size=(args.image_size, args.image_size),
            max_images_per_class=args.max_images_per_class,
            architectures=args.architectures,
            strategies=args.strategies,
            weight_modes=args.weight_modes,
        )