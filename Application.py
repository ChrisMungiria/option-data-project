# This is the main entry point for the application


# Imports
from Datasets import split_dataset
from im_utils import plot_random_images

def main():
    train_set, test_set = split_dataset()

    print(train_set.class_names)

if __name__ == "__main__":
    main()