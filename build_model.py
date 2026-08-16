#!/usr/bin/env python3
"""Stage 3a: embed tagged faces and build the Murty scoring model.

Produces:
  * data/embeddings.npz   -- 512-d embedding per tagged face crop (cached;
                             only missing crops are recomputed, so changing
                             tags doesn't force re-embedding).
  * data/scoring_model.pkl -- centroids (overall Murty, maternal, paternal,
                             per-branch), a calibrated cosine->%% mapping, and
                             optionally a logistic classifier.

Scoring approaches (both saved; selectable in score_face.py):
  * centroid   -- cosine similarity of a face to the Murty centroid, calibrated
                  to a 0-100 %% via a 1-D logistic fit on the tagged people.
  * classifier -- logistic regression on full embeddings. Trained ONLY if there
                  are >= ~30 faces on each side of the Murty/non-Murty label;
                  otherwise it falls back to centroid with a warning.

Per-person weighting throughout: each person contributes once (their mean
embedding), so someone photographed many times doesn't dominate.

Example:
    python build_model.py
    python build_model.py --min-classifier 30
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import defaultdict
from typing import Dict, List

import numpy as np

import config
from embeddings import FaceEmbedder, l2_normalize
from imaging import ImageLoadError, load_rgb
from scoring import calibrated_pct, sigmoid
from tagsdata import Person, group_people, load_tagged_faces


# --- embedding cache --------------------------------------------------------
def load_embedding_cache() -> Dict[str, np.ndarray]:
    if not config.EMBEDDINGS_NPZ.exists():
        return {}
    data = np.load(config.EMBEDDINGS_NPZ, allow_pickle=False)
    names = data["names"]
    embs = data["embeddings"]
    return {str(n): embs[i] for i, n in enumerate(names)}


def save_embedding_cache(cache: Dict[str, np.ndarray]) -> None:
    names = np.array(list(cache.keys()))
    embs = np.stack(list(cache.values())) if cache else np.zeros((0, 512), np.float32)
    np.savez(config.EMBEDDINGS_NPZ, names=names, embeddings=embs)


def ensure_embeddings(faces, embedder: FaceEmbedder,
                      cache: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Embed any tagged crop not already cached. Returns filename->embedding."""
    todo = [f for f in faces if f.filename not in cache]
    print(f"[embed] {len(cache)} cached, {len(todo)} to compute")
    failed = 0
    for i, f in enumerate(todo, 1):
        try:
            rgb = load_rgb(f.crop_path)
        except ImageLoadError as exc:
            print(f"[warn] {exc}")
            failed += 1
            continue
        ef = embedder.embed_largest(rgb)
        if ef is None:
            print(f"[warn] no face re-detected in crop {f.filename}; skipped")
            failed += 1
            continue
        cache[f.filename] = ef.embedding
        if i % 25 == 0 or i == len(todo):
            print(f"[embed] {i}/{len(todo)}")
    if todo:
        save_embedding_cache(cache)
        print(f"[embed] saved {config.EMBEDDINGS_NPZ} "
              f"({len(cache)} total, {failed} failed)")
    return cache


# --- centroids --------------------------------------------------------------
def person_mean(person: Person, cache: Dict[str, np.ndarray]) -> np.ndarray | None:
    vecs = [cache[f.filename] for f in person.faces if f.filename in cache]
    if not vecs:
        return None
    return l2_normalize(np.mean(np.stack(vecs), axis=0))


def centroid(person_means: List[np.ndarray], weights=None) -> np.ndarray:
    """Per-person centroid (already-normalized inputs), optionally weighted.

    Without weights every person counts equally. With weights (e.g. by
    generational distance from the grandparents), closer relatives pull the
    centroid more.
    """
    M = np.stack(person_means)
    if weights is None:
        return l2_normalize(np.mean(M, axis=0))
    w = np.asarray(weights, dtype=float).reshape(-1, 1)
    total = max(float(w.sum()), 1e-9)
    return l2_normalize((M * w).sum(axis=0) / total)


# --- genealogy weighting ----------------------------------------------------
def load_genealogy() -> Dict[str, int]:
    """Return {person_name: generation}.

    Primary source is the tagging app's people.json (set via the People page);
    people_meta.json, if present, overrides/supplements it.
    """
    out: Dict[str, int] = {}

    # 1) people.json (written by the tag app's People & generations page).
    if config.PEOPLE_JSON.exists():
        try:
            data = json.loads(config.PEOPLE_JSON.read_text(encoding="utf-8"))
            for name, entry in (data or {}).items():
                g = entry.get("generation") if isinstance(entry, dict) else None
                if isinstance(g, (int, float)):
                    out[name] = int(g)
        except (OSError, json.JSONDecodeError):
            pass

    # 2) people_meta.json overrides (manual/advanced editing).
    if config.PEOPLE_META.exists():
        try:
            data = json.loads(config.PEOPLE_META.read_text(encoding="utf-8"))
            gens = data.get("generations", {}) if isinstance(data, dict) else {}
            for name, entry in gens.items():
                g = entry.get("generation") if isinstance(entry, dict) else entry
                if isinstance(g, (int, float)):
                    out[name] = int(g)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[warn] could not read {config.PEOPLE_META}: {exc}")
    return out


def init_genealogy(people) -> None:
    """Scaffold people_meta.json pre-filled with every tagged person."""
    order = {"maternal": 0, "paternal": 1, "none": 2}
    gens = {}
    for p in sorted(people, key=lambda x: (order.get(x.murty_side, 3), x.name)):
        gens[p.name] = {"side": p.murty_side, "sex": p.sex, "generation": None}
    payload = {
        "__doc__": (
            "generation = generations removed from the 2 grandparents. "
            "0 = a grandparent (max weight), 1 = their child, 2 = grandchild, "
            "3 = great-grandchild, ... Higher generations are weighted less "
            "(weight = generation_decay ** generation). Fill in each "
            "'generation' number; null means 'use the neutral default weight'."
        ),
        "generation_decay": 0.5,
        "generations": gens,
    }
    config.PEOPLE_META.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def fit_calibration(pos_cos: List[float], neg_cos: List[float]):
    """Fit a 1-D logistic mapping cosine-to-Murty-centroid -> P(Murty).

    Uses leave-one-out cosines for Murty people (computed by the caller) so the
    positive class isn't trivially inflated by its own centroid.
    """
    from sklearn.linear_model import LogisticRegression

    X = np.array(pos_cos + neg_cos, dtype=float).reshape(-1, 1)
    y = np.array([1] * len(pos_cos) + [0] * len(neg_cos))
    if len(set(y.tolist())) < 2:
        # No negatives (or no positives): fall back to a fixed monotonic map
        # so a % can still be produced.
        return {"kind": "linear", "lo": 0.15, "hi": 0.55}
    clf = LogisticRegression(C=4.0, class_weight="balanced")
    clf.fit(X, y)
    return {"kind": "logistic",
            "coef": float(clf.coef_[0][0]),
            "intercept": float(clf.intercept_[0])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-classifier", type=int, default=30,
                    help="Min faces required on EACH side of the Murty label to "
                         "train the logistic classifier (default: 30).")
    ap.add_argument("--init-genealogy", action="store_true",
                    help="Scaffold people_meta.json with all tagged people so "
                         "you can set each person's generation, then exit.")
    ap.add_argument("--generation-decay", type=float, default=0.5,
                    help="Per-generation weight decay from the grandparents "
                         "(default 0.5 = halve each generation).")
    # Crops are single already-detected faces, so a smaller det_size detects
    # (and aligns) them reliably; 1024 is tuned for full group photos and
    # actually mis-detects tight crops.
    ap.add_argument("--det-size", type=int, default=640,
                    help="insightface det_size for embedding crops (default 640).")
    args = ap.parse_args(argv)

    config.ensure_dirs()
    faces = load_tagged_faces()
    if not faces:
        print("[error] no tagged faces found. Tag some faces first (tag_app.py).")
        return 1
    people = group_people(faces)
    print(f"[info] {len(faces)} tagged faces across {len(people)} people")

    if args.init_genealogy:
        init_genealogy(people)
        print(f"[info] wrote {config.PEOPLE_META}")
        print("       Fill in each person's 'generation' (0 = a grandparent, "
              "1 = their child, ...), then re-run: python build_model.py")
        return 0

    embedder = FaceEmbedder(det_size=args.det_size)
    cache = ensure_embeddings(faces, embedder, load_embedding_cache())

    # Per-person mean embeddings (drop people whose crops all failed to embed).
    pmeans: Dict[str, np.ndarray] = {}
    for p in people:
        m = person_mean(p, cache)
        if m is not None:
            pmeans[p.name] = m
    people = [p for p in people if p.name in pmeans]

    murty = [p for p in people if p.is_murty]
    nonmurty = [p for p in people if not p.is_murty]

    if not murty:
        print("[error] no Murty people tagged; cannot build a Murty model.")
        return 1

    # --- generational weights (distance from the 2 grandparents) ------------
    gen = load_genealogy()
    decay = args.generation_decay
    pweight: Dict[str, float] = {}
    for p in people:
        if p.is_murty and p.name in gen:
            pweight[p.name] = float(decay ** gen[p.name])
        else:
            pweight[p.name] = 1.0  # non-Murty or unknown generation: neutral
    if gen:
        unset = [p.name for p in murty if p.name not in gen]
        print(f"[info] generational weighting ON (decay={decay}): "
              f"{len(gen)} people have a generation set"
              + (f"; {len(unset)} Murty people still un-set (weight 1.0): "
                 f"{', '.join(unset[:6])}{'...' if len(unset) > 6 else ''}"
                 if unset else ""))
    elif config.PEOPLE_META.exists():
        print(f"[info] {config.PEOPLE_META.name} has no generations set yet -> "
              "everyone weighted equally. Fill in 'generation' values to weight "
              "by distance from the grandparents.")
    else:
        print("[info] no people_meta.json -> everyone weighted equally. "
              "Weight by generation with: python build_model.py --init-genealogy")

    def wts(persons):
        return [pweight[p.name] for p in persons]

    murty_centroid = centroid([pmeans[p.name] for p in murty], wts(murty))
    model = {
        "embedding_model": embedder.model_name,
        "centroids": {"murty": murty_centroid},
        "counts": {
            "people": len(people), "murty": len(murty),
            "nonmurty": len(nonmurty),
        },
        "weighting": {"generation_decay": decay,
                      "generations_set": len(gen),
                      "applied": bool(gen)},
    }
    if nonmurty:
        model["centroids"]["nonmurty"] = centroid([pmeans[p.name] for p in nonmurty])

    # Per-branch centroids (per-person + generational weighted).
    branch_people: Dict[str, List[str]] = defaultdict(list)
    for p in people:
        if p.branch:
            branch_people[p.branch].append(p.name)
    model["branch_centroids"] = {
        b: centroid([pmeans[n] for n in names], [pweight[n] for n in names])
        for b, names in branch_people.items() if len(names) >= 1
    }

    # --- calibration: leave-one-out cosine for Murty, direct for non-Murty ---
    murty_names = [p.name for p in murty]
    pos_cos: List[float] = []
    for name in murty_names:
        others = [n for n in murty_names if n != name]
        c = (centroid([pmeans[n] for n in others], [pweight[n] for n in others])
             if others else murty_centroid)
        pos_cos.append(float(np.dot(pmeans[name], c)))
    neg_cos = [float(np.dot(pmeans[p.name], murty_centroid)) for p in nonmurty]
    calib = fit_calibration(pos_cos, neg_cos)
    model["calibration"] = calib

    # --- optional full-embedding classifier ---------------------------------
    murty_faces = sum(len(p.faces) for p in murty)
    non_faces = sum(len(p.faces) for p in nonmurty)
    method = "centroid"
    if min(murty_faces, non_faces) >= args.min_classifier:
        from sklearn.linear_model import LogisticRegression

        X, y, w = [], [], []
        for p in people:
            # Each person's faces share the person's total weight (generational
            # x 1), so many photos of one person don't dominate.
            weight = pweight[p.name] / max(1, len(p.faces))
            for f in p.faces:
                if f.filename in cache:
                    X.append(cache[f.filename]); y.append(int(p.is_murty)); w.append(weight)
        clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced")
        clf.fit(np.stack(X), np.array(y), sample_weight=np.array(w))
        model["classifier"] = clf
        method = "classifier"
        print(f"[info] trained logistic classifier "
              f"({murty_faces} Murty / {non_faces} non-Murty faces)")
    else:
        print(f"[warn] not enough data for the classifier "
              f"({non_faces} non-Murty faces < {args.min_classifier} needed on the "
              f"smaller side). Falling back to the CENTROID method.")
    model["method"] = method

    with config.SCORING_MODEL.open("wb") as fh:
        pickle.dump(model, fh)
    print(f"[info] saved model -> {config.SCORING_MODEL} (method={method})")

    # --- report: full leaderboard, everyone ranked by cosine to Murty -------
    # Murty members use their leave-one-out cosine (centroid excluding
    # themselves) so they aren't unfairly boosted by their own embedding;
    # non-Murty use the direct cosine. Non-Murty rows are highlighted.
    entries = []  # (cosine, name, is_murty, pct)
    for name, cos in zip(murty_names, pos_cos):
        entries.append((cos, name, True, calibrated_pct(cos, calib)))
    for p, cos in zip(nonmurty, neg_cos):
        entries.append((cos, p.name, False, calibrated_pct(cos, calib)))
    entries.sort(key=lambda e: e[0], reverse=True)

    # Average Murty %% per generation (baseline each person is compared to).
    # Baseline uses Murty members only, grouped by their generation.
    gen_pcts: Dict[int, List[float]] = defaultdict(list)
    for cos, name, is_m, pct in entries:
        if is_m and name in gen:
            gen_pcts[gen[name]].append(pct)
    gen_avg = {g: float(np.mean(v)) for g, v in gen_pcts.items()}

    def gen_delta(name, pct):
        """Signed %%-point delta vs the average Murty in this person's gen."""
        g = gen.get(name)
        if g is None or g not in gen_avg:
            return None, None
        return g, pct - gen_avg[g]

    # Write the leaderboard to CSV (sortable / shareable).
    faces_per = {p.name: len(p.faces) for p in people}
    import csv as _csv
    with config.LEADERBOARD_CSV.open("w", newline="", encoding="utf-8") as fh:
        w = _csv.writer(fh)
        w.writerow(["rank", "person", "is_murty", "murty_pct", "cosine",
                    "generation", "gen_avg_pct", "vs_gen_avg", "faces"])
        for i, (cos, name, is_m, pct) in enumerate(entries, 1):
            g, delta = gen_delta(name, pct)
            w.writerow([i, name, "murty" if is_m else "non-murty",
                        f"{pct:.1f}", f"{cos:.4f}",
                        "" if g is None else g,
                        "" if g is None else f"{gen_avg[g]:.1f}",
                        "" if delta is None else f"{delta:+.1f}",
                        faces_per.get(name, "")])
    print(f"\n[info] leaderboard CSV -> {config.LEADERBOARD_CSV}")

    # ANSI color, disabled when stdout isn't a TTY (e.g. piped to a file).
    use_color = sys.stdout.isatty()
    YEL = "\033[93m" if use_color else ""   # non-Murty highlight
    GRN = "\033[32m" if use_color else ""   # above generation average
    RED = "\033[31m" if use_color else ""   # below generation average
    DIM = "\033[2m" if use_color else ""
    BLD = "\033[1m" if use_color else ""
    RST = "\033[0m" if use_color else ""

    def delta_str(delta):
        """Colored, fixed-width '+/-' vs the generation average."""
        if delta is None:
            return f"{'  · ':>7}"          # no generation set
        col = GRN if delta >= 0 else RED
        return f"{col}{delta:+6.1f}{RST}"

    print(f"\n{BLD}=== Murty resemblance leaderboard "
          f"(all people, {YEL}★ = non-Murty{RST}{BLD}) ==={RST}")
    print(f"  {'rank':>4}   {'%':>5}  {'cos':>6}  {'gen':>3}  {'vs.gen':>6}  person")
    for i, (cos, name, is_m, pct) in enumerate(entries, 1):
        g, delta = gen_delta(name, pct)
        gtxt = " · " if g is None else f"{g:>3}"
        row = (f"{pct:5.1f}  {cos:6.3f}  {gtxt:>3}  {delta_str(delta)}  {name}")
        if is_m:
            print(f"  {DIM}{i:>4}{RST}    {row}")
        else:
            print(f"  {DIM}{i:>4}{RST}  {YEL}★{RST} {row}  {YEL}[non-Murty]{RST}")
    print(f"\n  ({len(murty_names)} Murty, {YEL}{len(nonmurty)} non-Murty ★{RST}; "
          f"vs.gen = {GRN}+{RST}/{RED}-{RST} %%-points vs the average Murty in "
          "that generation)")

    print("\n[done] build score with: python score_face.py --image <photo>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
