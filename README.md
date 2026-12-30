# Option Data Science — Image Captioning Project
## Overview
- This project focuses on an image captioning pipeline, combining a Convolutional Neural Network (CNN) for image preprocessing and feature extraction with a Recurrent Neural Network (RNN) for generating captions.
## Deliverables (Jupyter Notebook)
- Network Architecture: Complete schematic architecture of the captioning network, explicitly detailing the CNN used for preprocessing.
- Preprocessing: Brief description of the image and text preprocessing steps.
- Code Implementation: Explicit code defining the CNN and RNN architectures used for captioning.
- Performance & Evaluation: Performance evolution curves during training, along with test example displays.

## Baseline Training
- Install the plotting dependency with `python -m pip install -r requirements.txt`.
- Run `python Application.py` to train with a class-stratified 70/10/20 train/validation/test split.
- Training curves are saved under `results/` as `model_accuracy.png` and `model_loss.png`.
- The validation split is used during training; the held-out test split is evaluated once after training.

## First Deliverable: Model Experiments
Run `python run_experiments.py` from the project root to evaluate the full twelve-run matrix:

| Architecture | Classification task | Class weighting |
| --- | --- | --- |
| Custom CNN | Five-class and photo/not-photo | No and yes |
| ResNet-18 inspired | Five-class and photo/not-photo | No and yes |
| MobileNetV2 transfer learning | Five-class and photo/not-photo | No and yes |

The five-class task predicts `painting`, `photo`, `schematics`, `sketch`, or `text`. The binary task predicts `photo` versus `not_photo`. All runs use the same seeded, stratified 70/10/20 split; class weights are calculated from each run's training split only. MobileNetV2 uses an ImageNet-pretrained frozen feature extractor and trains a new classification head, so the first run needs internet access to download its weights.

The custom CNN schematic is:

```text
128x128x3 input -> rescale -> [Conv2D(32) -> MaxPool] ->
[Conv2D(64) -> MaxPool] -> [Conv2D(128) -> MaxPool] ->
GlobalAveragePooling -> Dropout(0.4) -> Dense(64, L2) ->
Dropout(0.3) -> task-specific classification head
```

For all three models, the classification head uses sigmoid with one output for binary classification, and softmax with five outputs for multiclass classification. The ResNet-18 inspired model uses a global average pooling layer before that head. The transfer-learning schematic is:

```text
128x128x3 input -> MobileNetV2 preprocessing -> frozen MobileNetV2
(no top) -> GlobalAveragePooling -> Dropout(0.3) -> task-specific trainable head
```

Each run saves its final trained model, best validation-loss checkpoint, per-epoch history, plots, and per-class test metrics under `results/experiments/<run>/`. The runner generates `results/experiments/comparison_table.md` and `comparison_table.csv`: both list all 12 configurations immediately and fill in metrics after each run completes, so interrupted experiments still leave a current comparison table. `summary.csv` keeps the full run details, including class weights and per-class metrics. TensorBoard event files are separated by run under `logs/experiments/`. Options include `--epochs`, `--batch-size`, and `--image-size`.

## Live Training Charts
- Start TensorBoard from the project root with `tensorboard --logdir logs --host 127.0.0.1 --port 6006`.
- Open `http://127.0.0.1:6006` to view training and validation metrics. New epoch metrics appear while training runs.

## Final Defense & Demonstration
- Presentation (20 minutes): Overview of the global pipeline (using diagrams), synthetic explanation of processing steps, concise results (performance, convergence), and recommendations for pipeline improvement.
- Live Demonstration: Execution of the pipeline on a newly provided dataset. Image preprocessing and pre-trained model execution must be completed prior to the defense. Only the final cell of the captioning neural network should be adapted for evaluation on the provided dataset, followed by result analysis and interpretation.
