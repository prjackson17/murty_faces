"""Image loading helpers shared across the pipeline.

Centralizes two annoyances so every stage handles them the same way:
  * HEIC/HEIF (iPhone photos) support via pillow-heif, registered once.
  * Robust decoding of corrupt / truncated / unreadable files without crashing
    the whole batch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageFile, UnidentifiedImageError

# Some phone exports are slightly truncated; allow PIL to load what it can
# rather than throwing on the last few bytes.
ImageFile.LOAD_TRUNCATED_IMAGES = True

# Register HEIF/HEIC support if pillow-heif is available. iPhone photos are
# commonly .heic, so flag loudly (once) if the library is missing.
_HEIF_OK = False
try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    _HEIF_OK = True
except Exception:  # pragma: no cover - optional dependency
    _HEIF_OK = False


class ImageLoadError(Exception):
    """Raised when an image cannot be decoded into an RGB array."""


def heif_available() -> bool:
    return _HEIF_OK


def load_rgb(path: str | Path) -> np.ndarray:
    """Load an image as an HxWx3 uint8 RGB numpy array.

    Raises ImageLoadError (never a bare PIL/OS error) so callers can log and
    continue over a batch of mixed / occasionally-corrupt photos.
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix in {".heic", ".heif"} and not _HEIF_OK:
        raise ImageLoadError(
            f"{path.name}: HEIC/HEIF file but pillow-heif is not installed "
            f"(run: pip install pillow-heif)."
        )

    try:
        with Image.open(path) as img:
            # EXIF orientation matters a lot for phone photos; apply it so
            # faces aren't detected sideways.
            try:
                from PIL import ImageOps

                img = ImageOps.exif_transpose(img)
            except Exception:
                pass
            rgb = img.convert("RGB")
            return np.asarray(rgb, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageLoadError(f"{path.name}: could not decode ({exc}).") from exc


def is_probably_image(path: str | Path, supported_exts: set[str]) -> bool:
    return Path(path).suffix.lower() in supported_exts
