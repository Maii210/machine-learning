"""
Corta audios largos en clips de 1 segundo para el dataset.

USO:
  1. Crear carpeta 'audios_raw/' dentro de reconocimiento_audio/
  2. Dentro de audios_raw/, poner un archivo WAV por persona:
       audios_raw/Victor_Avalos.wav
       audios_raw/Stefany_Espinoza.wav
       ...
  3. Ejecutar:  python cortar_audio.py
  4. Los clips se guardan en dataset/<nombre>/clip_001.wav, clip_002.wav, ...
"""

import os
from pathlib import Path
import numpy as np

try:
    import librosa
    import soundfile as sf
except ImportError:
    print('Instala dependencias: pip install librosa soundfile')
    exit(1)

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / 'audios_raw'
DATASET_DIR = ROOT / 'dataset'

SR = 16000
CLIP_DURATION = 1.0

def cortar_audio(audio_path: Path, output_dir: Path):
    """Corta un audio largo en clips de 1 segundo."""
    y, sr = librosa.load(audio_path, sr=SR, mono=True)
    samples_per_clip = int(SR * CLIP_DURATION)
    n_clips = len(y) // samples_per_clip

    output_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for i in range(n_clips):
        start = i * samples_per_clip
        end = start + samples_per_clip
        clip = y[start:end]

        rms = np.sqrt(np.mean(clip ** 2))
        if rms < 0.005:
            continue

        count += 1
        out_path = output_dir / f'clip_{count:03d}.wav'
        sf.write(str(out_path), clip, SR)

    return count


def main():
    if not RAW_DIR.exists():
        print(f'Creá la carpeta: {RAW_DIR}')
        print('Y poné dentro un .wav por persona, ej: Victor_Avalos.wav')
        RAW_DIR.mkdir(exist_ok=True)
        return

    wav_files = list(RAW_DIR.glob('*.wav')) + list(RAW_DIR.glob('*.mp3')) + list(RAW_DIR.glob('*.m4a'))
    if not wav_files:
        print(f'No hay archivos de audio en {RAW_DIR}')
        print('Poné un .wav por persona, ej: Victor_Avalos.wav')
        return

    print(f'Encontrados {len(wav_files)} archivos de audio\n')

    for audio_file in sorted(wav_files):
        speaker_name = audio_file.stem
        output_dir = DATASET_DIR / speaker_name
        print(f'Cortando: {audio_file.name}')
        n = cortar_audio(audio_file, output_dir)
        print(f'  → {n} clips guardados en {output_dir}\n')

    print('¡Listo! Ahora podés entrenar con: python -m src.train')


if __name__ == '__main__':
    main()
