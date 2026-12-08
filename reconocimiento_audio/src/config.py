from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / 'dataset'
MODELS = ROOT / 'models'
RESULTS = ROOT / 'resultados'

SPEAKERS = [
    'Victor_Avalos',
    'Stefany_Espinoza',
    'Willian_Gonza',
    'Alexander_Oropeza',
    'Boris_Ramos',
    'Miguel_Rodriguez',
    'Mariel_Terrazas',
]
SPEAKER_LABELS = [
    'V. Avalos',
    'S. Espinoza',
    'W. Gonza',
    'A. Oropeza',
    'B. Ramos',
    'M. Rodríguez',
    'M. Terrazas',
]

SR = 22050
SECONDS = 1
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 512
SHAPE = (N_MELS, 1 + SR * SECONDS // HOP_LENGTH, 1)  # (128, 44, 1)

for p in (MODELS, RESULTS):
    p.mkdir(exist_ok=True)
