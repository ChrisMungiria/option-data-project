# This file is responsible for defining the models used in the application

def build_model(input_shape, num_classes):
    """
    Builds and returns a simple neural network model.

    Parameters:
    input_shape (tuple): The shape of the input data.
    num_classes (int): The number of output classes.

    Returns:
    model: A compiled Keras model.
    """
    print("Building a model with input shape:", input_shape, "and number of classes:", num_classes)