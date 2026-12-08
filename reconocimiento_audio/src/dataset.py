import numpy as np
from sklearn.model_selection import train_test_split
from .config import DATASET, SPEAKERS, MODELS
from .preprocessing import features


def load_dataset(test_size=0.15, val_size=0.15, seed=42):
    """Descubre todos los WAV del dataset y los divide en train/val/test."""
    paths, labels = [], []
    for idx, speaker in enumerate(SPEAKERS):
        speaker_dir = DATASET / speaker
        if not speaker_dir.exists():
            print(f'  ADVERTENCIA: carpeta {speaker_dir} no existe, saltando...')
            continue
        wavs = sorted(speaker_dir.glob('*.wav'))
        if not wavs:
            print(f'  ADVERTENCIA: {speaker} no tiene archivos WAV')
            continue
        for wav in wavs:
            paths.append(wav)
            labels.append(idx)
    paths, labels = np.array(paths), np.array(labels)

    if len(paths) == 0:
        raise ValueError(
            f'No se encontraron audios en {DATASET}. '
            'Ejecutá primero: python cortar_audio.py'
        )

    X_rest, X_test, y_rest, y_test = train_test_split(
        paths, labels, test_size=test_size, random_state=seed, stratify=labels
    )
    val_frac = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=val_frac, random_state=seed, stratify=y_rest
    )
    return {
        'train': (X_train, y_train),
        'val': (X_val, y_val),
        'test': (X_test, y_test),
    }


def load_arrays(split):
    """Carga (o genera y cachea) los espectrogramas de un split."""
    cache_x = MODELS / f'dataset_{split}_X.npy'
    cache_y = MODELS / f'dataset_{split}_y.npy'
    if cache_x.exists() and cache_y.exists():
        print(f'  [{split}] Cargando desde caché...')
        return np.load(cache_x), np.load(cache_y)

    data = load_dataset()
    paths, labels = data[split]
    X, y = [], []
    total = len(paths)
    for i, (p, lbl) in enumerate(zip(paths, labels)):
        if (i + 1) % 50 == 0 or i == 0:
            print(f'  [{split}] Procesando {i+1}/{total}...')
        try:
            X.append(features(p))
            y.append(lbl)
        except Exception:
            continue

    X, y = np.stack(X), np.array(y)
    np.save(cache_x, X)
    np.save(cache_y, y)
    print(f'  [{split}] {len(X)} muestras procesadas y guardadas en caché')
    return X, y
