from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CLOSED_DIR = BASE_DIR / "Close-Eyes"
OPEN_DIR = BASE_DIR / "Open-Eyes"
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

IMG_SIZE = 64
SAMPLES_PER_CLASS = 10000
SEED = 42

CLOSED_LABEL = 0
OPEN_LABEL = 1

MODEL_PATH = MODELS_DIR / "eye_state_cnn.keras"
FACE_LANDMARKER_PATH = MODELS_DIR / "face_landmarker.task"
ALARM_SECONDS = 2.0

for folder in (DATA_DIR, MODELS_DIR, REPORTS_DIR):
    folder.mkdir(exist_ok=True)


