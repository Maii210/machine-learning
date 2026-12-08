from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE_DATA = ROOT.parent / 'archive' / '16000_pcm_speeches'
MODELS = ROOT / 'models'
RESULTS = ROOT / 'resultados'

SPEAKERS = [
    'Benjamin_Netanyau',
    'Jens_Stoltenberg',
    'Julia_Gillard',
    'Magaret_Tarcher',
    'Nelson_Mandela',
]
SPEAKER_LABELS = [
    'B. Netanyahu',
    'J. Stoltenberg',
    'J. Gillard',
    'M. Thatcher',
    'N. Mandela',
]

SR = 22050
SECONDS = 1
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 512
SHAPE = (N_MELS, 1 + SR * SECONDS // HOP_LENGTH, 1)  # (128, 44, 1)

for p in (MODELS, RESULTS):
    p.mkdir(exist_ok=True)
