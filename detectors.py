"""Pluggable face detectors.

Two backends are supported so the project can survive a dlib install failure:

  * "face_recognition" (dlib-based) -- simplest API, good default accuracy.
  * "mediapipe"                     -- pure-pip fallback, also gives a
                                       detection confidence score.

Both return a list of ``Detection`` objects in a single normalized box
format, so Stage 1 (extract) and Stage 3 (score) can share detection code.
Backends are imported lazily so importing this module never requires both
libraries to be installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class Detection:
    """A single detected face in absolute pixel coordinates.

    Box is (left, top, right, bottom) with the origin at the top-left of the
    image. ``confidence`` is None for backends that don't provide one.
    """

    left: int
    top: int
    right: int
    bottom: int
    confidence: Optional[float] = None

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top


class Detector:
    """Base interface: given an RGB uint8 image, return a list of Detections."""

    name = "base"

    def detect(self, rgb: np.ndarray) -> List[Detection]:  # pragma: no cover
        raise NotImplementedError


class FaceRecognitionDetector(Detector):
    name = "face_recognition"

    def __init__(self, model: str = "hog", upsample: int = 1):
        # model: "hog" (fast, CPU) or "cnn" (slower, more accurate, GPU helps).
        try:
            import face_recognition  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "The 'face_recognition' backend requires the face_recognition "
                "package (which needs dlib). Install it, or use "
                "--detector mediapipe. See the README for the dlib/cmake setup "
                "note."
            ) from exc
        self.model = model
        self.upsample = upsample

    def detect(self, rgb: np.ndarray) -> List[Detection]:
        import face_recognition

        # face_recognition returns boxes as (top, right, bottom, left).
        locations = face_recognition.face_locations(
            rgb, number_of_times_to_upsample=self.upsample, model=self.model
        )
        dets: List[Detection] = []
        for top, right, bottom, left in locations:
            dets.append(
                Detection(
                    left=int(left),
                    top=int(top),
                    right=int(right),
                    bottom=int(bottom),
                    confidence=None,  # dlib HOG/CNN don't expose a clean score
                )
            )
        return dets


class MediapipeDetector(Detector):
    name = "mediapipe"

    def __init__(self, min_confidence: float = 0.5):
        # Recent mediapipe wheels ship only the Tasks API (no mp.solutions),
        # which needs a model asset on disk. We download/cache it via models.py.
        try:
            import mediapipe as mp  # noqa: F401
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "The 'mediapipe' backend requires the mediapipe package. "
                "Install it (pip install mediapipe), or use "
                "--detector face_recognition."
            ) from exc

        import models

        model_path = models.ensure_model("face_detector")
        self.min_confidence = min_confidence
        base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
        options = vision.FaceDetectorOptions(
            base_options=base_options,
            min_detection_confidence=min_confidence,
        )
        # Create the detector once and reuse it across images.
        self._detector = vision.FaceDetector.create_from_options(options)

    def detect(self, rgb: np.ndarray) -> List[Detection]:
        import mediapipe as mp

        h, w = rgb.shape[:2]
        # Tasks API needs a contiguous uint8 SRGB mp.Image.
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb, dtype=np.uint8),
        )
        result = self._detector.detect(mp_image)

        dets: List[Detection] = []
        for det in result.detections or []:
            bb = det.bounding_box  # origin_x, origin_y, width, height (pixels)
            left = int(bb.origin_x)
            top = int(bb.origin_y)
            right = int(bb.origin_x + bb.width)
            bottom = int(bb.origin_y + bb.height)
            # Clamp to image bounds; boxes can spill past edges.
            left = max(0, min(left, w))
            top = max(0, min(top, h))
            right = max(0, min(right, w))
            bottom = max(0, min(bottom, h))
            if right <= left or bottom <= top:
                continue
            score = None
            if det.categories:
                score = float(det.categories[0].score)
            dets.append(
                Detection(left=left, top=top, right=right, bottom=bottom,
                          confidence=score)
            )
        return dets


class InsightFaceDetector(Detector):
    name = "insightface"

    def __init__(self, model: str = "buffalo_l", det_size: int = 1024,
                 det_thresh: float = 0.5):
        # SCRFD detector via insightface. Strong on multi-person / group photos
        # and the basis for Stage 3 embeddings. Pure-pip (onnxruntime), no dlib.
        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "The 'insightface' backend requires insightface + onnxruntime "
                "(pip install insightface onnxruntime). Or use "
                "--detector mediapipe / --detector face_recognition."
            ) from exc

        # Load only the detection module for Stage 1 (skips embedding/genderage
        # compute, so extraction is much faster). ctx_id=-1 => CPU.
        self._app = FaceAnalysis(
            name=model,
            allowed_modules=["detection"],
            providers=["CPUExecutionProvider"],
        )
        self._app.prepare(ctx_id=-1, det_size=(det_size, det_size),
                          det_thresh=det_thresh)

    def detect(self, rgb: np.ndarray) -> List[Detection]:
        h, w = rgb.shape[:2]
        # insightface expects BGR (OpenCV convention).
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        faces = self._app.get(bgr)
        dets: List[Detection] = []
        for f in faces:
            x1, y1, x2, y2 = (int(v) for v in f.bbox)
            left = max(0, min(x1, w))
            top = max(0, min(y1, h))
            right = max(0, min(x2, w))
            bottom = max(0, min(y2, h))
            if right <= left or bottom <= top:
                continue
            score = float(f.det_score) if getattr(f, "det_score", None) is not None else None
            dets.append(Detection(left=left, top=top, right=right, bottom=bottom,
                                  confidence=score))
        return dets


def get_detector(name: str, **kwargs) -> Detector:
    """Factory: return a detector backend by name."""
    name = (name or "").lower()
    if name in {"insightface", "scrfd", "if"}:
        return InsightFaceDetector(**kwargs)
    if name in {"face_recognition", "dlib", "fr"}:
        return FaceRecognitionDetector(**kwargs)
    if name in {"mediapipe", "mp"}:
        return MediapipeDetector(**kwargs)
    raise ValueError(
        f"Unknown detector '{name}'. Use 'insightface', 'mediapipe', or "
        f"'face_recognition'."
    )
