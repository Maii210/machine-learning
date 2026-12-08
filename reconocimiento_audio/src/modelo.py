from tensorflow import keras
from .config import SHAPE


def crear_modelo(classes):
    """CNN secuencial: 3 bloques Conv2D+MaxPool -> Dense -> Softmax."""
    L = keras.layers
    model = keras.Sequential([
        L.Input(SHAPE),
        L.Conv2D(32, 3, activation='relu'),
        L.MaxPooling2D(),
        L.Conv2D(64, 3, activation='relu'),
        L.MaxPooling2D(),
        L.Conv2D(128, 3, activation='relu'),
        L.MaxPooling2D(),
        L.Flatten(),
        L.Dense(128, activation='relu'),
        L.Dropout(0.3),
        L.Dense(classes, activation='softmax'),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
    )
    return model
