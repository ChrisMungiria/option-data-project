# This file is responsible for training the defined models inside Models.py

def train_model(model, train_data, val_data, epochs=10):
    """
    Trains the given model using the provided training and validation data.

    Parameters:
    model: The model to be trained.
    train_data: The training dataset.
    val_data: The validation dataset.
    epochs (int): Number of epochs to train the model.

    Returns:
    history: A history object containing training metrics.
    """
    print(f"Training model for {epochs} epochs...")