# This is the main entry point for the application

import Datasets
import Models
import trainer


def main():
    data_dir = "data"
    image_size = (128, 128)
    batch_size = 8
    epochs = 10


    train_set, validation_set, test_set, class_names, _ = Datasets.get_dataset(
        data_dir,
        image_size,
        batch_size,
    )

    image_h = image_size[0]
    image_w = image_size[1]

    model = Models.build_basic_cnn_model(num_classes=len(class_names), input_shape=(image_h, image_w, 3))

    trainer.train_model(model, train_set, validation_set, epochs=epochs)
    print("Final test metrics:", model.evaluate(test_set, return_dict=True))

if __name__ == "__main__":
    main()