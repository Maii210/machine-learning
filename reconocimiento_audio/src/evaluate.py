import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, ConfusionMatrixDisplay,
    accuracy_score, f1_score, recall_score,
)
from tensorflow import keras
from .config import MODELS, RESULTS
from .dataset import load_arrays


def evaluate():
    labels = json.loads((MODELS / 'hablantes_labels.json').read_text())
    model = keras.models.load_model(MODELS / 'hablantes.keras')

    print('Cargando datos de prueba...')
    X_test, y_test = load_arrays('test')
    print(f'Prueba: {len(X_test)} muestras\n')

    pred = model.predict(X_test, verbose=0).argmax(axis=1)

    # Métricas obligatorias
    acc = accuracy_score(y_test, pred)
    sens = recall_score(y_test, pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, pred, average='weighted', zero_division=0)

    print(f'=== Métricas obligatorias (CNN) ===')
    print(f'Exactitud (Accuracy):     {acc:.4f}')
    print(f'Sensibilidad (Recall):    {sens:.4f}')
    print(f'F1-Score:                 {f1:.4f}\n')

    # Reporte de clasificación completo
    print(classification_report(
        y_test, pred,
        labels=np.arange(len(labels)),
        target_names=labels,
        zero_division=0,
    ))
    report = classification_report(
        y_test, pred,
        labels=np.arange(len(labels)),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).T.to_csv(RESULTS / 'hablantes_metricas.csv')

    # Matriz de confusión
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred,
        labels=np.arange(len(labels)),
        display_labels=labels,
        ax=ax, xticks_rotation=35,
    )
    fig.tight_layout()
    fig.savefig(RESULTS / 'hablantes_confusion.png', dpi=150)
    plt.close(fig)

    # Curvas de entrenamiento
    h = pd.read_csv(RESULTS / 'hablantes_historial.csv')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, k in zip(axes, ['accuracy', 'loss']):
        ax.plot(h[k], label='Entrenamiento')
        ax.plot(h['val_' + k], label='Validación')
        ax.set_title(k.title())
        ax.set_xlabel('Época')
        ax.legend()
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / 'hablantes_curvas.png', dpi=150)
    plt.close(fig)

    print(f'Resultados guardados en {RESULTS}')


if __name__ == '__main__':
    evaluate()
