# This is the main entry point for the application
import os
import pandas as pd
import tensorflow_utils as tfu
from Datasets import get_datasets
from Models import build_model
from trainer import train_model, evaluate_model
from im_utils import (
    plot_history_accuracy,
    plot_history_loss,
    plot_confusion_matrix,
)

# ================= CONFIGURATION =================
DATA_DIR = "photo"
PHOTO_FOLDER_NAME = "photo"   # Rename to match your exact photo subfolder name inside data/
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20
TRANSFER_BACKBONE = "VGG19"    # Options: "VGG19" or "InceptionV3"
# =================================================


def main():
    print("=== TouNum — Livrable 1: Binary Image Classification (Photo vs. Non-Photo) ===")
    tfu.configure_gpu()

    # 1. Load stratified Train / Val / Test datasets
    train_ds, val_ds, test_ds, class_names, y_train = get_datasets(
        data_dir=DATA_DIR,
        photo_folder_name=PHOTO_FOLDER_NAME,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
    )

    # 2. Compute balanced class weights for the imbalance comparison
    balanced_weights = tfu.get_class_weights(y_train)

    # 3. Experiment matrix (2 architectures x 2 class-weight strategies)
    experiments = [
        {"arch": "custom_cnn", "use_weights": False, "name": "CustomCNN_Binary_NoWeights"},
        {"arch": "custom_cnn", "use_weights": True,  "name": "CustomCNN_Binary_ClassWeights"},
        {"arch": TRANSFER_BACKBONE, "use_weights": False, "name": f"{TRANSFER_BACKBONE}_Binary_NoWeights"},
        {"arch": TRANSFER_BACKBONE, "use_weights": True,  "name": f"{TRANSFER_BACKBONE}_Binary_ClassWeights"},
    ]

    results_rows = []
    trained_models = {}

    for exp in experiments:
        model = build_model(
            input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
            num_classes=2,
            architecture=exp["arch"],
        )

        # Print architecture summary once per architecture type
        if not exp["use_weights"]:
            model.summary()

        cw = balanced_weights if exp["use_weights"] else None

        history = train_model(
            model=model,
            train_data=train_ds,
            val_data=val_ds,
            epochs=EPOCHS,
            class_weight=cw,
            model_name=exp["name"],
        )

        # Plot accuracy & loss curves
        plot_history_accuracy(history, model_name=exp["name"])
        plot_history_loss(history, model_name=exp["name"])

        # Evaluate on Validation set (keep Test set untouched until final selection)
        val_metrics = evaluate_model(model, val_ds, class_names=class_names)
        print(f"\n--- Validation Results: {exp['name']} ---")
        print(val_metrics["report"])
        plot_confusion_matrix(val_metrics["confusion_matrix"], class_names, model_name=f"{exp['name']}_Val")

        results_rows.append({
            "Model": exp["name"],
            "Architecture": exp["arch"],
            "Strategy": "Binary (Photo / Non-Photo)",
            "Class Weight": "Yes" if exp["use_weights"] else "No",
            "Val Accuracy": round(val_metrics["accuracy"], 4),
            "Val Precision": round(val_metrics["precision"], 4),
            "Val Recall": round(val_metrics["recall"], 4),
            "Val F1-Score": round(val_metrics["f1_score"], 4),
            "Val AUC": round(val_metrics["auc"], 4),
        })
        trained_models[exp["name"]] = model

    # 4. Summary Comparison Table
    results_df = pd.DataFrame(results_rows).sort_values(by="Val F1-Score", ascending=False)
    os.makedirs("results", exist_ok=True)
    results_df.to_csv("results/binary_results_summary.csv", index=False)

    print("\n================ SYNTHÈSE DES RÉSULTATS (VALIDATION) ================")
    print(results_df.to_string(index=False))

    # 5. Final evaluation of the best model on the untouched Test Set
    best_model_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_model_name]

    print(f"\n================ TEST SET EVALUATION ({best_model_name}) ================")
    test_metrics = evaluate_model(best_model, test_ds, class_names=class_names)
    print(test_metrics["report"])
    print(f"Test Accuracy: {test_metrics['accuracy']:.4f} | Test F1-Score: {test_metrics['f1_score']:.4f} | Test AUC: {test_metrics['auc']:.4f}")
    plot_confusion_matrix(test_metrics["confusion_matrix"], class_names, model_name=f"{best_model_name}_TEST")

    print("\nTo inspect training curves in TensorBoard, run:")
    print("  tensorboard --logdir logs/fit")


if __name__ == "__main__":
    main()