# Option Data Science — Image Captioning Project
## Overview
- This project focuses on an image captioning pipeline, combining a Convolutional Neural Network (CNN) for image preprocessing and feature extraction with a Recurrent Neural Network (RNN) for generating captions.
## Deliverables (Jupyter Notebook)
- Network Architecture: Complete schematic architecture of the captioning network, explicitly detailing the CNN used for preprocessing.
- Preprocessing: Brief description of the image and text preprocessing steps.
- Code Implementation: Explicit code defining the CNN and RNN architectures used for captioning.
- Performance & Evaluation: Performance evolution curves during training, along with test example displays.

## Dataset Preview
- Install the plotting dependency with `python -m pip install -r requirements.txt`.
- Run `python Application.py` to print the 80/20 split sizes and generate a plot with three random images per dataset class.
- The plot is saved to `results/random_images_by_class.png`.

## Livrable 1 - Binary classification (photo vs. other)
- Put the dataset in `data/` (one folder per category, e.g. `data/Photo`, `data/Painting`...) or set the `LEYENDA_DATA` environment variable to its location. The data is git-ignored.
- If the photo folder is not named `Photo`, set `LEYENDA_PHOTO_CLASS`.
- Notebook: `Livrable1_Classification_Binaire.ipynb` (explanations, curves, analysis).
- Script: `python Application.py` trains and compares the 3 models; `python Application.py --max-per-class 500` for a quick test.
- Code layout:
  - `Datasets.py`: scan / cleaning, binary labels, stratified train/val/test split, `tf.data` pipeline, class weights
  - `Models.py`: baseline CNN, regularized CNN, MobileNetV2 transfer model
  - `trainer.py`: training, early stopping, transfer fine-tuning, evaluation
  - `im_utils.py`: architecture diagrams, learning curves, confusion matrix, error analysis
- Plots are saved in `results/`.

## Final Defense & Demonstration
- Presentation (20 minutes): Overview of the global pipeline (using diagrams), synthetic explanation of processing steps, concise results (performance, convergence), and recommendations for pipeline improvement.
- Live Demonstration: Execution of the pipeline on a newly provided dataset. Image preprocessing and pre-trained model execution must be completed prior to the defense. Only the final cell of the captioning neural network should be adapted for evaluation on the provided dataset, followed by result analysis and interpretation.
