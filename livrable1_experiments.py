# Livrable 1 - full comparison requested by the tutor:
#   architectures  x  classification strategies  x  class weights
#
#   python livrable1_experiments.py                  -> the 12 runs (3 architectures x 2 strategies x 2)
#   python livrable1_experiments.py --architectures baseline_cnn mobilenetv2_transfer
#                                                    -> only the 8 required runs (no MLP)
#   python livrable1_experiments.py --with-4-classes -> adds the optional 4-class strategy (no schematics)
#   python livrable1_experiments.py --refresh        -> starts again from zero
#
# Every finished run is saved at once in results/experiments/. If the script is interrupted,
# run the same command again: it continues with the missing runs.
#
# Curves in TensorBoard:
#   python -m tensorboard.main --logdir results/experiments/logs


# Imports
import argparse
import json
import pathlib
import shutil

import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score

from Datasets import (PHOTO_CLASS, build_binary_frame, clean_scan, compute_class_weights, get_results_dir,
                      make_tf_dataset, scan_dataset, split_binary)
from Models import build_baseline_cnn, build_mlp, build_transfer_model
from im_utils import plot_architecture, plot_confusion_matrix, plot_history
from tensorflow_utils import set_seed
from trainer import get_callbacks, get_tensorboard, train_model, train_transfer_model

INPUT_SHAPE = (224, 224, 3)
IMAGE_SIZE = INPUT_SHAPE[:2]
ARCHITECTURES = ["baseline_cnn", "mobilenetv2_transfer", "mlp"]


def parse_args():
    parser = argparse.ArgumentParser(description="Livrable 1 - architectures x strategies x class weights")
    parser.add_argument("--architectures", nargs="+", choices=ARCHITECTURES, default=ARCHITECTURES)
    parser.add_argument("--with-4-classes", action="store_true", help="add the 4-class strategy (no schematics)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--max-per-class", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=pathlib.Path, default=get_results_dir() / "experiments")
    parser.add_argument("--refresh", action="store_true", help="ignore the runs already finished")
    return parser.parse_args()


def get_class_names(strategy, sources):
    """
    Returns the class names of a strategy; the label of an image is its position in this list.
    """
    if strategy == "binary":
        return ["other", PHOTO_CLASS]
    if strategy == "5 classes":
        return sorted(sources)
    return sorted(source for source in sources if source != "schematics")  # 4 classes


def label_frame(frame, strategy, class_names):
    """
    Replaces the label column by the label of the given strategy. The images and the split do not change,
    except for the 4-class strategy, where the schematics are left out.
    """
    if strategy == "binary":
        return frame.assign(label=(frame["source"] == PHOTO_CLASS).astype(int))
    frame = frame[frame["source"].isin(class_names)]
    return frame.assign(label=frame["source"].map(class_names.index))


def train_run(architecture, n_outputs, train_set, val_set, epochs, class_weight, log_dir):
    """
    Trains one model, with early stopping. Returns (model, history, epoch where fine-tuning starts).
    """
    if architecture == "mobilenetv2_transfer":
        model, base = build_transfer_model(INPUT_SHAPE, num_classes=n_outputs)
        history, finetune_start = train_transfer_model(
            model, base, train_set, val_set, epochs_head=min(epochs, 10), epochs_finetune=min(epochs, 10),
            class_weight=class_weight, log_dir=log_dir)
        return model, history, finetune_start
    build = build_mlp if architecture == "mlp" else build_baseline_cnn
    model = build(INPUT_SHAPE, num_classes=n_outputs)
    history = train_model(model, train_set, val_set, epochs=epochs, class_weight=class_weight,
                          callbacks=[*get_callbacks(patience=5, reduce_lr=False), get_tensorboard(log_dir)])
    return model, history, None


def evaluate(model, frame, batch_size, class_names):
    """
    Predicts a frame. Returns (scores, true labels, predicted labels).

    "accuracy" and "f1_macro" are measured on the classes of the strategy. The "photo" scores always
    answer the same question, photo or not?, so they can be compared between strategies.
    """
    prob = model.predict(make_tf_dataset(frame, IMAGE_SIZE, batch_size), verbose=0)
    if len(prob) != len(frame):
        raise ValueError("Some images failed to decode: re-run Datasets.scan_dataset(refresh=True)")
    pred = (prob.ravel() >= 0.5).astype(int) if prob.shape[1] == 1 else prob.argmax(axis=1)
    true = frame["label"].to_numpy()
    photo = class_names.index(PHOTO_CLASS)
    scores = {"accuracy": accuracy_score(true, pred),
              "f1_macro": f1_score(true, pred, average="macro", zero_division=0),
              "photo_precision": precision_score(true == photo, pred == photo, zero_division=0),
              "photo_recall": recall_score(true == photo, pred == photo, zero_division=0),
              "photo_f1": f1_score(true == photo, pred == photo, zero_division=0)}
    return scores, true, pred


def main():
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    table_path, model_path = output_dir / "comparison.csv", output_dir / "best_model.keras"
    settings = {"epochs": args.epochs, "max_per_class": args.max_per_class, "seed": args.seed}
    keys = ["architecture", "strategy", "class_weights"]

    # DATA: same cleaning, sampling and split as the notebook
    scan, _ = clean_scan(scan_dataset())
    frame = build_binary_frame(scan, max_per_class=args.max_per_class, seed=args.seed)
    train_frame, val_frame, test_frame = split_binary(frame, seed=args.seed)
    sources = sorted(frame["source"].unique())
    print(f"train {len(train_frame)} | val {len(val_frame)} | test {len(test_frame)}")

    table = pd.DataFrame()
    if table_path.exists() and not args.refresh:
        table = pd.read_csv(table_path)
        if not (table[list(settings)] == pd.Series(settings)).all(axis=None):
            raise SystemExit(f"{table_path} was made with other settings: add --refresh to start again.")

    strategies = ["binary", "5 classes"] + (["4 classes"] if args.with_4_classes else [])
    runs = [(a, s, w) for a in args.architectures for s in strategies for w in ("with", "without")]

    # TRAINING
    for number, (architecture, strategy, weighting) in enumerate(runs, start=1):
        title = f"[{number}/{len(runs)}] {architecture} | {strategy} | {weighting} class weights"
        if len(table) and (table[keys] == [architecture, strategy, weighting]).all(axis=1).any():
            print(f"{title}: already done, skipped")
            continue
        print(f"\n{title}", flush=True)
        name = f"{architecture}_{strategy.replace(' ', '_')}_{weighting}_weights"
        class_names = get_class_names(strategy, sources)
        train_labels = label_frame(train_frame, strategy, class_names)
        val_labels = label_frame(val_frame, strategy, class_names)
        weights = compute_class_weights(train_labels) if weighting == "with" else None
        print("class weights:", weights)

        tf.keras.backend.clear_session()
        set_seed(args.seed)
        log_dir = output_dir / "logs" / name
        shutil.rmtree(log_dir, ignore_errors=True)  # remove the curves of an interrupted run
        model, history, finetune_start = train_run(
            architecture, 1 if strategy == "binary" else len(class_names),
            make_tf_dataset(train_labels, IMAGE_SIZE, args.batch_size, shuffle=True, seed=args.seed),
            make_tf_dataset(val_labels, IMAGE_SIZE, args.batch_size), args.epochs, weights, log_dir)

        scores, true, pred = evaluate(model, val_labels, args.batch_size, class_names)
        print({key: round(value, 4) for key, value in scores.items()})
        plot_history(history, title=name, marker_epoch=finetune_start, output_path=output_dir / f"{name}_curves.png")
        matrix = confusion_matrix(true, pred, labels=range(len(class_names)))
        plot_confusion_matrix(matrix, title=f"{name}\n(validation)", labels=class_names,
                              output_path=output_dir / f"{name}_confusion.png")
        if architecture != "mobilenetv2_transfer":
            plot_architecture(model, output_path=output_dir / f"{architecture}_{strategy.replace(' ', '_')}_architecture.png")

        # Only the best model is kept on disk. The 4-class models never see schematics, so their
        # scores come from an easier problem: they are not candidates.
        candidates = table[table["strategy"] != "4 classes"] if len(table) else table
        if strategy != "4 classes" and (candidates.empty or scores["photo_f1"] > candidates["photo_f1"].max()):
            model.save(model_path, include_optimizer=False)
        row = dict(zip(keys, (architecture, strategy, weighting)), **scores, **settings)
        table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
        table.to_csv(table_path, index=False)

    print("\nValidation results:")
    print(table.drop(columns=list(settings)).round(4).to_string(index=False))

    # FINAL EVALUATION: only the selected model (best photo F1 on validation) sees the test set
    candidates = table[table["strategy"] != "4 classes"]
    best = candidates.loc[candidates["photo_f1"].idxmax()]
    class_names = get_class_names(best["strategy"], sources)
    test_labels = label_frame(test_frame, best["strategy"], class_names)
    scores, true, pred = evaluate(tf.keras.models.load_model(model_path), test_labels, args.batch_size, class_names)
    print(f"\nSelected model: {best['architecture']} | {best['strategy']} | {best['class_weights']} class weights")
    print("Test results:")
    print(classification_report(true, pred, labels=range(len(class_names)), target_names=class_names,
                                digits=4, zero_division=0))
    plot_confusion_matrix(confusion_matrix(true, pred, labels=range(len(class_names))), labels=class_names,
                          title=f"Selected model: {best['architecture']}\n(test)",
                          output_path=output_dir / "selected_model_test_confusion.png")
    result = {**{key: best[key] for key in keys}, **{key: float(value) for key, value in scores.items()}}
    (output_dir / "selected_model_test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Finished. Everything is saved in {output_dir}")


if __name__ == "__main__":
    main()
