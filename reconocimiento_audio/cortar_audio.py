"""
Corta audios largos en clips de 1 segundo para el dataset.

USO:
  1. Crear carpeta 'audios_raw/' dentro de reconocimiento_audio/
  2. Dentro de audios_raw/, poner un archivo por persona:
       audios_raw/Victor_Avalos.ogg
       audios_raw/Stefany_Espinoza.mp4
       ...
  3. Ejecutar:  python cortar_audio.py
  4. Los clips se guardan en dataset/<nombre>/clip_001.wav, clip_002.wav, ...
"""

import subprocess
import tempfile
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

FFMPEG_FORMATS = {'.mp4', '.ogg', '.opus', '.m4a', '.webm', '.aac', '.wma'}


def get_ffmpeg_path():
    """Busca ffmpeg en imageio-ffmpeg o en el PATH."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass
    return 'ffmpeg'


def convert_to_wav(audio_path: Path) -> Path:
    """Convierte cualquier formato a WAV temporal usando ffmpeg."""
    ffmpeg = get_ffmpeg_path()
    tmp = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    tmp.close()
    subprocess.run(
        [ffmpeg, '-y', '-i', str(audio_path), '-ar', str(SR),
         '-ac', '1', '-f', 'wav', tmp.name],
        capture_output=True,
    )
    return Path(tmp.name)


def cortar_audio(audio_path: Path, output_dir: Path):
    """Corta un audio largo en clips de 1 segundo."""
    wav_tmp = None
    load_path = audio_path

    if audio_path.suffix.lower() in FFMPEG_FORMATS:
        print(f'  Convirtiendo {audio_path.suffix} a WAV...')
        wav_tmp = convert_to_wav(audio_path)
        load_path = wav_tmp

    y, sr = librosa.load(load_path, sr=SR, mono=True)

    if wav_tmp and wav_tmp.exists():
        wav_tmp.unlink()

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
        print('Y poné dentro un archivo por persona, ej: Victor_Avalos.ogg')
        RAW_DIR.mkdir(exist_ok=True)
        return

    extensions = ['*.wav', '*.mp3', '*.m4a', '*.ogg', '*.opus', '*.mp4', '*.webm']
    audio_files = []
    for ext in extensions:
        audio_files.extend(RAW_DIR.glob(ext))

    if not audio_files:
        print(f'No hay archivos de audio en {RAW_DIR}')
        return

    print(f'Encontrados {len(audio_files)} archivos de audio\n')

    for audio_file in sorted(audio_files):
        speaker_name = audio_file.stem
        output_dir = DATASET_DIR / speaker_name
        print(f'Cortando: {audio_file.name}')
        n = cortar_audio(audio_file, output_dir)
        print(f'  >> {n} clips guardados en {output_dir}\n')

    print('¡Listo! Ahora podés entrenar con: python -m src.train')


if __name__ == '__main__':
    main()
