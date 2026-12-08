import librosa
import numpy as np
from .config import SR, SECONDS, N_MELS, N_FFT, HOP_LENGTH, SHAPE


def features(source):
    """Convierte un archivo de audio en un espectrograma Mel normalizado."""
    y, _ = librosa.load(source, sr=SR, mono=True)
    if not len(y) or not np.isfinite(y).all() or np.max(np.abs(y)) < 0.001:
        raise ValueError('Audio vacío, silencioso o inválido')
    y, _ = librosa.effects.trim(y, top_db=35, frame_length=512, hop_length=128)
    y = librosa.util.normalize(y)
    y = librosa.util.fix_length(y, size=SR * SECONDS)
    mel = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    db = librosa.power_to_db(mel, ref=np.max, top_db=80)
    x = np.clip((db + 80) / 80, 0, 1).astype('float32')[..., None]
    assert x.shape == SHAPE, f'Shape {x.shape} != {SHAPE}'
    return x
