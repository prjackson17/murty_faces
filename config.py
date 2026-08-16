"""Central configuration for the murty_faces pipeline.

All paths and tunable defaults live here so the pipeline can grow without
hunting for hardcoded strings. Every value can be overridden with an
environment variable (optionally loaded from a local .env file), which keeps
the photo library location configurable as it moves around / grows.
"""

from __future__ import annotations

import os
from pathlib import Path

# Load a local .env if python-dotenv is installed. It is optional: the module
# still works with plain environment variables or the defaults below.
try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv is a convenience, not required
    pass


def _path(env_key: str, default: str) -> Path:
    """Resolve a path from the environment, falling back to a project default."""
    return Path(os.environ.get(env_key, default)).expanduser().resolve()


def _int(env_key: str, default: int) -> int:
    try:
        return int(os.environ.get(env_key, default))
    except (TypeError, ValueError):
        return default


def _float(env_key: str, default: float) -> float:
    try:
        return float(os.environ.get(env_key, default))
    except (TypeError, ValueError):
        return default


# --- Base directories -------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.resolve()
DATA_DIR = _path("MF_DATA_DIR", str(PROJECT_ROOT / "data"))

# Stage 1: raw input photos and extracted face crops.
RAW_PHOTOS_DIR = _path("MF_RAW_PHOTOS_DIR", str(DATA_DIR / "raw_photos"))
EXTRACTED_FACES_DIR = _path("MF_EXTRACTED_FACES_DIR", str(DATA_DIR / "extracted_faces"))
MANIFEST_CSV = _path("MF_MANIFEST_CSV", str(EXTRACTED_FACES_DIR / "manifest.csv"))

# Stage 2: tagging state.
PEOPLE_JSON = _path("MF_PEOPLE_JSON", str(DATA_DIR / "people.json"))
TAGS_CSV = _path("MF_TAGS_CSV", str(DATA_DIR / "tags.csv"))
# Optional per-person genealogy (generations from the 2 grandparents) used to
# weight each person's contribution to the Murty model. Filled by the user;
# scaffold it with: python build_model.py --init-genealogy
PEOPLE_META = _path("MF_PEOPLE_META", str(DATA_DIR / "people_meta.json"))

# Stage 3: embeddings + models.
EMBEDDINGS_NPZ = _path("MF_EMBEDDINGS_NPZ", str(DATA_DIR / "embeddings.npz"))
SCORING_MODEL = _path("MF_SCORING_MODEL", str(DATA_DIR / "scoring_model.pkl"))
LEADERBOARD_CSV = _path("MF_LEADERBOARD_CSV", str(DATA_DIR / "leaderboard.csv"))
SCORE_OUTPUT_DIR = _path("MF_SCORE_OUTPUT_DIR", str(DATA_DIR / "scored"))

# Stage 4: gender-separated face morphs.
MORPHS_DIR = _path("MF_MORPHS_DIR", str(DATA_DIR / "morphs"))

# Downloaded model assets (mediapipe Tasks .tflite/.task files, etc.).
MODELS_DIR = _path("MF_MODELS_DIR", str(DATA_DIR / "models"))

# --- Tunable defaults -------------------------------------------------------
# Padding added around a detected face box before cropping (fraction of box
# size on each side). Loose crops leave room for alignment later.
CROP_PADDING = _float("MF_CROP_PADDING", 0.25)

# Minimum face size (pixels, width and height) to keep. Smaller detections are
# usually background people or false positives and hurt downstream embeddings.
MIN_FACE_SIZE = _int("MF_MIN_FACE_SIZE", 60)

# Default detector backend for Stage 1: "insightface", "mediapipe", or
# "face_recognition". insightface (SCRFD) is the default because it handles
# multi-person group photos far better and also yields the 512-d embeddings
# Stage 3 uses.
DEFAULT_DETECTOR = os.environ.get("MF_DEFAULT_DETECTOR", "insightface")

# insightface settings. Larger det_size = better small-face recall, slower.
INSIGHTFACE_MODEL = os.environ.get("MF_INSIGHTFACE_MODEL", "buffalo_l")
INSIGHTFACE_DET_SIZE = _int("MF_INSIGHTFACE_DET_SIZE", 1024)

# Image extensions we attempt to read. HEIC/HEIF require pillow-heif.
SUPPORTED_IMAGE_EXTS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp",
    ".heic", ".heif",
}


def ensure_dirs() -> None:
    """Create the directories the pipeline writes to, if missing."""
    for d in (DATA_DIR, RAW_PHOTOS_DIR, EXTRACTED_FACES_DIR, SCORE_OUTPUT_DIR,
              MODELS_DIR, MORPHS_DIR):
        d.mkdir(parents=True, exist_ok=True)
