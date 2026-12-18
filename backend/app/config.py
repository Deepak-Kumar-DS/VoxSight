from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
MODEL_DIR = BACKEND / "models"
UPLOAD_DIR = BACKEND / "uploads"
MODEL_PATH = Path(os.getenv("VOXSIGHT_MODEL_PATH", MODEL_DIR / "lipread_ctc.int8.onnx"))
TOKENS_PATH = Path(os.getenv("VOXSIGHT_TOKENS_PATH", MODEL_DIR / "tokens.json"))
MAX_UPLOAD_MB = int(os.getenv("VOXSIGHT_MAX_UPLOAD_MB", "500"))
MAX_VIDEO_SECONDS = int(os.getenv("VOXSIGHT_MAX_VIDEO_SECONDS", "120"))
CORS_ORIGINS = os.getenv("VOXSIGHT_CORS_ORIGINS", "*").split(",")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
