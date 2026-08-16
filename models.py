"""Download + cache mediapipe Tasks model assets.

mediapipe's Tasks API (the only API shipped in recent wheels) needs a model
file on disk. We fetch these once into config.MODELS_DIR and reuse them. The
same mechanism serves the Stage 4 face-morph work, which needs the landmarker.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import config

# Google's hosted mediapipe model garden assets.
MODEL_URLS = {
    # BlazeFace short-range face detector (bounding boxes).
    "face_detector": (
        "https://storage.googleapis.com/mediapipe-models/face_detector/"
        "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
    ),
    # 478-point face mesh landmarker (used later for morph alignment).
    "face_landmarker": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task"
    ),
}

MODEL_FILENAMES = {
    "face_detector": "blaze_face_short_range.tflite",
    "face_landmarker": "face_landmarker.task",
}


def ensure_model(name: str) -> Path:
    """Return the local path to model `name`, downloading it if missing."""
    if name not in MODEL_URLS:
        raise ValueError(f"Unknown model '{name}'. Known: {list(MODEL_URLS)}")

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dest = config.MODELS_DIR / MODEL_FILENAMES[name]
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    url = MODEL_URLS[name]
    print(f"[models] downloading '{name}' -> {dest} ...")
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)
    except Exception as exc:  # network / disk failure
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to download mediapipe model '{name}' from {url} ({exc}). "
            f"Check your connection, or download it manually to {dest}."
        ) from exc
    print(f"[models] done ({dest.stat().st_size // 1024} KB)")
    return dest
