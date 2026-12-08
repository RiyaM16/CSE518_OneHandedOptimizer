"""Central place for filesystem locations used across the project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
FRONTEND_DIR = ROOT / "frontend"
EVAL_DIR = ROOT / "evaluation"
TRAINING_DATA = DATA_DIR / "training_data.json"
EVALUATION_DATA = DATA_DIR / "evaluation_data.json"
