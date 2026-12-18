# This is the main entry point for the application
#
# Livrable 1 - binary classification (photo vs. other):
#   python Application.py                      -> trains and compares the 3 models
#   python Application.py --model transfer     -> only one model
#   python Application.py --max-per-class 500  -> quick test on a subset


# Imports
import argparse

from Datasets import (PHOTO_CLASS, build_binary_frame, clean_scan, compute_class_weights, get_results_dir,
                      make_tf_dataset, scan_dataset, split_binary, summarize_scan)
from Models import build_baseline_cnn, build_regularized_cnn, build_transfer_model
from im_utils import (plot_architecture, plot_confusion_matrix, plot_dataset_summary,
                      plot_errors_by_source, plot_history, plot_misclassified, plot_random_images)
from tensorflow_utils import get_devices, get_tensorflow_version, set_seed
from trainer import (best_epoch_summary, classification_summary, compare_models, errors_by_source,
                     get_callbacks, predict_frame, train_model, train_transfer_model)


def parse_args():
    parser = argparse.ArgumentParser(description="Livrable 1 - photo vs. other classifier")
    parser.add_argument("--model", choices=["baseline", "regularized", "transfer", "all"], default="all")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    print(f"TensorFlow {get_tensorflow_version()} | GPU: {get_devices()}")

    # VARIABLE DEFINITIONS
    input_shape = (args.image_size, args.image_size, 3)
    image_size = input_shape[:2]
    results_dir = get_results_dir()

    # DATA EXPLORATION
    scan = scan_dataset()
    print(summarize_scan(scan))
    scan, cleaning_report = clean_scan(scan)
    print(cleaning_report)
    plot_dataset_summary(scan)
    plot_random_images(seed=args.seed)

    # TRAIN/VALIDATION/TEST SPLIT
    frame = build_binary_frame(scan, photo_class=PHOTO_CLASS, max_per_class=args.max_per_class, seed=args.seed)
    train_frame, val_frame, test_frame = split_binary(frame, seed=args.seed)
    class_weight = compute_class_weights(train_frame)
    print(f"train {len(train_frame)} | val {len(val_frame)} | test {len(test_frame)} | class weights {class_weight}")

    train_set = make_tf_dataset(train_frame, image_size, args.batch_size, shuffle=True, seed=args.seed)
    val_set = make_tf_dataset(val_frame, image_size, args.batch_size)
    test_set = make_tf_dataset(test_frame, image_size, args.batch_size)

    # MODEL BUILDING AND TRAINING
    models = {}
    if args.model in ("baseline", "all"):
        model = build_baseline_cnn(input_shape)
        plot_architecture(model)
        history = train_model(model, train_set, val_set, epochs=args.epochs, class_weight=class_weight)
        plot_history(history, title="baseline_cnn")
        print(best_epoch_summary(history))
        models["baseline_cnn"] = model

    if args.model in ("regularized", "all"):
        model = build_regularized_cnn(input_shape)
        plot_architecture(model)
        history = train_model(model, train_set, val_set, epochs=max(args.epochs, 30),
                              class_weight=class_weight, callbacks=get_callbacks(patience=5))
        plot_history(history, title="regularized_cnn")
        print(best_epoch_summary(history))
        models["regularized_cnn"] = model

    if args.model in ("transfer", "all"):
        model, base = build_transfer_model(input_shape)
        plot_architecture(model)
        history, finetune_start = train_transfer_model(
            model, base, train_set, val_set, epochs_head=min(args.epochs, 10),
            epochs_finetune=min(args.epochs, 10), class_weight=class_weight)
        plot_history(history, title="mobilenetv2_transfer", marker_epoch=finetune_start)
        print(best_epoch_summary(history))
        models["mobilenetv2_transfer"] = model

    # MODEL SELECTION (on validation)
    comparison = compare_models(models, val_set)
    print(comparison.round(4))
    comparison.to_csv(results_dir / "model_comparison.csv")
    best_name = comparison["f1"].idxmax()
    best_model = models[best_name]
    print(f"Selected model: {best_name}")

    # FINAL EVALUATION (on test, used once)
    results = predict_frame(best_model, test_frame, test_set)
    matrix = classification_summary(results)
    plot_confusion_matrix(matrix, title=f"Confusion matrix - {best_name}")
    per_source = errors_by_source(results)
    print(per_source)
    plot_errors_by_source(per_source)
    plot_misclassified(results)

    # SAVE
    models_dir = results_dir / "models"
    models_dir.mkdir(exist_ok=True)
    best_model.save(models_dir / "photo_classifier.keras")
    print(f"Model saved to {models_dir / 'photo_classifier.keras'}")


if __name__ == "__main__":
    main()
