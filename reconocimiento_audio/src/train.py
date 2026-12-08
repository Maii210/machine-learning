import json
import pandas as pd
from tensorflow import keras
from .config import MODELS, RESULTS, SPEAKERS, SPEAKER_LABELS
from .dataset import load_arrays
from .modelo import crear_modelo


def train(epochs=50):
    keras.utils.set_random_seed(42)

    print('Cargando datos de entrenamiento...')
    X_train, y_train = load_arrays('train')
    print('Cargando datos de validación...')
    X_val, y_val = load_arrays('val')

    print(f'\nEntrenamiento: {len(X_train)} muestras')
    print(f'Validación:    {len(X_val)} muestras')
    print(f'Clases:        {SPEAKER_LABELS}\n')

    model = crear_modelo(len(SPEAKERS))
    model.summary()

    h = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=32,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor='val_loss', patience=5, restore_best_weights=True
            )
        ],
    )

    model.save(MODELS / 'hablantes.keras')
    (MODELS / 'hablantes_labels.json').write_text(json.dumps(SPEAKER_LABELS))
    pd.DataFrame(h.history).to_csv(RESULTS / 'hablantes_historial.csv', index=False)
    print(f'\nModelo guardado en {MODELS / "hablantes.keras"}')


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=50)
    a = p.parse_args()
    train(a.epochs)
