"""Face embedding via insightface (shared by Stage 3 scoring and Stage 4 morph).

Wraps insightface's FaceAnalysis to produce L2-normalized 512-d ArcFace
embeddings (buffalo_l) plus the 5-point landmarks used for morph alignment.
Reusing the same backend we already detect with means no extra dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

import config


@dataclass
class EmbeddedFace:
    bbox: np.ndarray          # [x1, y1, x2, y2]
    det_score: float
    embedding: np.ndarray     # 512-d, L2-normalized (cosine == dot product)
    kps: Optional[np.ndarray] # 5x2 landmarks (eyes, nose, mouth corners)
    sex: Optional[str]        # 'M' / 'F' from insightface genderage (advisory)
    age: Optional[int]
    lmk106: Optional[np.ndarray] = None  # 106x2 dense landmarks (for morphing)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return float((x2 - x1) * (y2 - y1))


class FaceEmbedder:
    def __init__(self, model: str = None, det_size: int = None):
        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "Scoring/morph needs insightface + onnxruntime "
                "(pip install insightface onnxruntime)."
            ) from exc
        model = model or config.INSIGHTFACE_MODEL
        det = det_size or config.INSIGHTFACE_DET_SIZE
        # Full pipeline: detection + recognition (+ genderage).
        self.app = FaceAnalysis(name=model, providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=-1, det_size=(det, det))
        self.model_name = f"insightface/{model}"

    def embed_image(self, rgb: np.ndarray) -> List[EmbeddedFace]:
        """Detect and embed every face in an RGB image."""
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        faces = self.app.get(bgr)
        out: List[EmbeddedFace] = []
        for f in faces:
            emb = getattr(f, "normed_embedding", None)
            if emb is None:
                continue
            lmk = getattr(f, "landmark_2d_106", None)
            out.append(EmbeddedFace(
                bbox=np.asarray(f.bbox, dtype=float),
                det_score=float(getattr(f, "det_score", 0.0)),
                embedding=np.asarray(emb, dtype=np.float32),
                kps=np.asarray(f.kps, dtype=np.float32) if getattr(f, "kps", None) is not None else None,
                sex=getattr(f, "sex", None),
                age=int(f.age) if getattr(f, "age", None) is not None else None,
                lmk106=np.asarray(lmk, dtype=np.float32) if lmk is not None else None,
            ))
        return out

    def embed_largest(self, rgb: np.ndarray) -> Optional[EmbeddedFace]:
        """Embed only the largest face (used on already-cropped single faces)."""
        faces = self.embed_image(rgb)
        if not faces:
            return None
        return max(faces, key=lambda f: f.area)


def l2_normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity. Inputs need not be pre-normalized."""
    return float(np.dot(l2_normalize(a), l2_normalize(b)))
