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

## Final Defense & Demonstration
- Presentation (20 minutes): Overview of the global pipeline (using diagrams), synthetic explanation of processing steps, concise results (performance, convergence), and recommendations for pipeline improvement.
- Live Demonstration: Execution of the pipeline on a newly provided dataset. Image preprocessing and pre-trained model execution must be completed prior to the defense. Only the final cell of the captioning neural network should be adapted for evaluation on the provided dataset, followed by result analysis and interpretation.
