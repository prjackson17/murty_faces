"""Shared scoring logic: turn a face embedding into a Murty %% + side/branch.

Used by build_model.py (for its report) and score_face.py.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

import config
from embeddings import l2_normalize


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def calibrated_pct(cos: float, calib: dict) -> float:
    """Map cosine-to-Murty-centroid to a 0-100 %% using the fitted calibration."""
    if calib.get("kind") == "logistic":
        z = calib["coef"] * cos + calib["intercept"]
        return float(sigmoid(np.array(z)) * 100.0)
    lo, hi = calib.get("lo", 0.15), calib.get("hi", 0.55)
    return float(np.clip((cos - lo) / (hi - lo), 0, 1) * 100.0)


def load_model(path: Path = None) -> dict:
    path = Path(path or config.SCORING_MODEL)
    if not path.exists():
        raise FileNotFoundError(
            f"No scoring model at {path}. Run: python build_model.py"
        )
    with path.open("rb") as fh:
        return pickle.load(fh)


def score_embedding(emb: np.ndarray, model: dict, method: str = "auto") -> dict:
    """Score one embedding. Returns pct, per-side cosines, leaning side, branch."""
    emb = l2_normalize(np.asarray(emb, dtype=float))
    cents = model["centroids"]
    cos_murty = float(np.dot(emb, cents["murty"]))

    use_classifier = (
        method == "classifier"
        or (method == "auto" and model.get("method") == "classifier")
    ) and model.get("classifier") is not None

    if use_classifier:
        proba = model["classifier"].predict_proba(emb.reshape(1, -1))[0][1]
        pct, basis = float(proba * 100.0), "classifier"
    else:
        pct, basis = calibrated_pct(cos_murty, model["calibration"]), "centroid"

    res = {"pct": pct, "basis": basis, "cos_murty": cos_murty,
           "branch": None, "branch_cos": None}

    branches = model.get("branch_centroids") or {}
    if branches:
        name, cvec = max(branches.items(), key=lambda kv: np.dot(emb, kv[1]))
        res["branch"], res["branch_cos"] = name, float(np.dot(emb, cvec))
    return res
