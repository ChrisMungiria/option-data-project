# This is the main entry point for the application


# Imports
from Datasets import split_dataset
from Models import build_model
from im_utils import plot_random_images

def main():

    # VARIABLE DEFINITIONS
    input_shape = (224, 224, 3)
    image_size = input_shape[:2]

    # TRAIN/TEST SPLIT
    train_set, test_set = split_dataset(image_size=image_size)
    num_classes = len(train_set.class_names)

    # MODEL BUILDING
    model = build_model(input_shape=input_shape, num_classes=num_classes)

if __name__ == "__main__":
    main()