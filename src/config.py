"""Project paths and frame-quality settings."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
REPORTS_DIR = ROOT_DIR / "reports"
DATA_DIR = ROOT_DIR / "data"
WEB_DIR = ROOT_DIR / "web"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
DATASET_PATH = DATA_DIR / "frame_quality.npz"

RANDOM_STATE = 42
DEFAULT_CV_FOLDS = 3
IMAGE_SIZE = 64

CLASS_NAMES = {0: "sharp", 1: "blurred", 2: "noisy", 3: "low_contrast"}
CLASS_LABELS = [0, 1, 2, 3]
