import json
from tensorflow import keras
from .config import MODELS


def load_model():
    """Carga el modelo entrenado y sus etiquetas."""
    model = keras.models.load_model(MODELS / 'hablantes.keras')
    labels = json.loads((MODELS / 'hablantes_labels.json').read_text())
    return model, labels


def predict(model_labels, x):
    """Predice el hablante y retorna las puntuaciones ordenadas."""
    model, labels = model_labels
    scores = model.predict(x[None, ...], verbose=0)[0]
    return sorted(
        zip(labels, map(float, scores)),
        key=lambda p: p[1],
        reverse=True,
    )
