#!/usr/bin/env python3
"""Stage 4: build gender-separated "average face" morphs of the Murty family.

For each group (murty_side x sex) it aligns every tagged face, warps each one to
the group's *average face shape* via Delaunay triangulation, and averages the
warped pixels. Warping to a common shape (rather than just overlaying aligned
crops) keeps features registered, so the composite stays sharp instead of
ghosting. Averaging is PER PERSON first, then across people, so a relative
photographed many times doesn't dominate.

Outputs go to data/morphs/:
  * <side>_<sex>.jpg          e.g. maternal_female.jpg, paternal_male.jpg
  * <side>_all.jpg            both sexes for a side
  * murty_<sex>.jpg           whole Murty family by sex
  * _contact_sheet.jpg        all morphs tiled together

Example:
    python build_morph.py
    python build_morph.py --size 256 --min-people 3 --include-none
    python build_morph.py --simple            # old aligned-average (no warp)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config
from embeddings import FaceEmbedder
from imaging import ImageLoadError, load_rgb
from tagsdata import group_people, load_tagged_faces

# One aligned face = (image HxWx3 float32, landmarks (106+8)x2 float32).
AlignedFace = Tuple[np.ndarray, np.ndarray]


def boundary_points(size: int) -> np.ndarray:
    """8 fixed canvas anchor points so triangulation covers the whole image."""
    s = size - 1
    m = s // 2
    return np.array([[0, 0], [m, 0], [s, 0], [0, m], [s, m],
                     [0, s], [m, s], [s, s]], dtype=np.float32)


def align(rgb: np.ndarray, kps: np.ndarray, lmk106: np.ndarray,
          size: int) -> Optional[AlignedFace]:
    """Align an image + its 106 landmarks to the canonical face via the 5 kps."""
    from insightface.utils import face_align

    M = face_align.estimate_norm(kps, image_size=size)  # 2x3 affine
    img = cv2.warpAffine(rgb, M, (size, size)).astype(np.float32)
    lmk = lmk106.dot(M[:, :2].T) + M[:, 2]              # apply same transform
    pts = np.vstack([lmk, boundary_points(size)]).astype(np.float32)
    return img, pts


def delaunay_triangles(points: np.ndarray, size: int) -> List[Tuple[int, int, int]]:
    """Delaunay triangulation -> triangles as index triples into `points`."""
    subdiv = cv2.Subdiv2D((0, 0, size, size))
    for x, y in points:
        subdiv.insert((float(np.clip(x, 0, size - 1)),
                       float(np.clip(y, 0, size - 1))))
    # Match triangle vertices back to point indices by nearest neighbour.
    def nearest(px, py):
        d = np.sum((points - [px, py]) ** 2, axis=1)
        return int(np.argmin(d))
    tris = []
    for t in subdiv.getTriangleList():
        verts = [(t[0], t[1]), (t[2], t[3]), (t[4], t[5])]
        if all(0 <= vx <= size and 0 <= vy <= size for vx, vy in verts):
            tris.append(tuple(nearest(vx, vy) for vx, vy in verts))
    return tris


def _warp_triangle(src, dst, t_src, t_dst):
    """Affine-warp one triangle from src into dst (accumulating with a mask)."""
    r1 = cv2.boundingRect(np.float32([t_src]))
    r2 = cv2.boundingRect(np.float32([t_dst]))
    x1, y1, w1, h1 = r1
    x2, y2, w2, h2 = r2
    if w1 <= 0 or h1 <= 0 or w2 <= 0 or h2 <= 0:
        return
    t1 = np.float32([(p[0] - x1, p[1] - y1) for p in t_src])
    t2 = np.float32([(p[0] - x2, p[1] - y2) for p in t_dst])
    src_crop = src[y1:y1 + h1, x1:x1 + w1]
    if src_crop.size == 0:
        return
    M = cv2.getAffineTransform(t1, t2)
    warped = cv2.warpAffine(src_crop, M, (w2, h2), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REFLECT_101)
    mask = np.zeros((h2, w2, 3), np.float32)
    cv2.fillConvexPoly(mask, np.int32(t2), (1, 1, 1), cv2.LINE_AA, 0)
    dst[y2:y2 + h2, x2:x2 + w2] = (
        dst[y2:y2 + h2, x2:x2 + w2] * (1 - mask) + warped * mask)


def warp_to_shape(img, src_pts, dst_pts, tris, size) -> np.ndarray:
    """Warp a whole face so its features land on dst_pts."""
    out = np.zeros((size, size, 3), np.float32)
    for i, j, k in tris:
        _warp_triangle(img, out, [src_pts[i], src_pts[j], src_pts[k]],
                       [dst_pts[i], dst_pts[j], dst_pts[k]])
    return out


def morph_delaunay(group: Dict[str, List[AlignedFace]], size: int) -> np.ndarray:
    """Shape-normalized average of a group. `group` maps person -> aligned faces."""
    # Per-person-equal face weights (weights sum to 1 across the group).
    faces, weights = [], []
    n_people = len(group)
    for _, aligned in group.items():
        w_person = 1.0 / n_people
        for af in aligned:
            faces.append(af)
            weights.append(w_person / len(aligned))
    weights = np.array(weights, dtype=np.float32)

    # Average face shape, then triangulate it once.
    avg_pts = sum(w * pts for w, (_, pts) in zip(weights, faces))
    tris = delaunay_triangles(avg_pts, size)

    acc = np.zeros((size, size, 3), np.float32)
    for w, (img, pts) in zip(weights, faces):
        acc += w * warp_to_shape(img, pts, avg_pts, tris, size)
    return np.clip(acc, 0, 255).astype(np.uint8)


def morph_simple(group: Dict[str, List[AlignedFace]]) -> np.ndarray:
    """Old method: per-person aligned mean, then mean across people (soft)."""
    person_means = [np.mean(np.stack([af[0] for af in aligned]), axis=0)
                    for aligned in group.values()]
    return np.clip(np.mean(np.stack(person_means), axis=0), 0, 255).astype(np.uint8)


def load_generations() -> Dict[str, int]:
    """Read {person_name: generation} from people.json (set on the People page)."""
    gens: Dict[str, int] = {}
    if config.PEOPLE_JSON.exists():
        try:
            data = json.loads(config.PEOPLE_JSON.read_text(encoding="utf-8"))
            for name, entry in (data or {}).items():
                g = entry.get("generation") if isinstance(entry, dict) else None
                if isinstance(g, (int, float)):
                    gens[name] = int(g)
        except (OSError, json.JSONDecodeError):
            pass
    return gens


def _font(size: int):
    for name in ("Arial.ttf", "DejaVuSans-Bold.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def contact_sheet(items, size, cols=4):
    if not items:
        return None
    cap = max(22, size // 8)
    cw, ch = size, size + cap
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cw, rows * ch), (20, 22, 28))
    draw = ImageDraw.Draw(sheet)
    font = _font(max(14, size // 14))
    for i, (label, path) in enumerate(items):
        r, c = divmod(i, cols)
        x, y = c * cw, r * ch
        sheet.paste(Image.open(path), (x, y))
        tb = draw.textbbox((0, 0), label, font=font)
        draw.text((x + (cw - (tb[2] - tb[0])) // 2, y + size + 3), label,
                  fill=(235, 235, 235), font=font)
    return sheet


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", type=int, default=256,
                    help="Aligned face size in px; multiple of 112 or 128 "
                         "(default: 256).")
    ap.add_argument("--min-people", type=int, default=2)
    ap.add_argument("--include-none", action="store_true")
    ap.add_argument("--simple", action="store_true",
                    help="Use the old aligned-average (no Delaunay warp).")
    ap.add_argument("--people", nargs="+", metavar="NAME",
                    help="Morph just these named people together into one "
                         "composite (instead of the side/sex groups).")
    ap.add_argument("--generation", type=int, metavar="N",
                    help="Morph one Murty generation (0=grandparents, 1=parents, "
                         "...) split by sex — e.g. --generation 1 makes the "
                         "'next sibling' faces for the parent generation.")
    ap.add_argument("--out", default=None,
                    help="Output path for the --people morph.")
    ap.add_argument("--det-size", type=int, default=640)
    args = ap.parse_args(argv)

    config.ensure_dirs()
    faces = load_tagged_faces()
    if not faces:
        print("[error] no tagged faces. Run tag_app.py first.")
        return 1
    people = group_people(faces)
    method = "aligned-average" if args.simple else "delaunay-warp"
    print(f"[info] {len(faces)} faces / {len(people)} people; method={method}; "
          f"aligning...")

    # If specific people were requested, resolve them and align only those.
    targets = people
    gens = load_generations()
    if args.people:
        by_lower = {p.name.lower(): p for p in people}
        resolved, missing = [], []
        for q in args.people:
            p = by_lower.get(q.strip().lower())
            (resolved if p else missing).append(p if p else q)
        if missing:
            print(f"[warn] not found (check spelling): {', '.join(missing)}")
        if len(resolved) < 1:
            print("[error] none of the requested people were found.")
            return 1
        targets = resolved
    elif args.generation is not None:
        # Only Murty members of the requested generation.
        targets = [p for p in people
                   if p.is_murty and gens.get(p.name) == args.generation]
        if not targets:
            print(f"[error] no Murty people with generation {args.generation} set "
                  "(set generations on the tag app's People page).")
            return 1
        print(f"[info] generation {args.generation}: {len(targets)} Murty people "
              f"({', '.join(sorted(p.name for p in targets))})")

    embedder = FaceEmbedder(det_size=args.det_size)

    # Aligned faces per person (needs the 106-pt landmarks for the warp).
    pfaces: Dict[str, List[AlignedFace]] = {}
    dropped = 0
    for i, p in enumerate(targets, 1):
        aligned = []
        for f in p.faces:
            try:
                rgb = load_rgb(f.crop_path)
            except ImageLoadError:
                continue
            ef = embedder.embed_largest(rgb)
            if ef is None or ef.kps is None or ef.lmk106 is None:
                dropped += 1
                continue
            a = align(rgb, ef.kps, ef.lmk106, args.size)
            if a is not None:
                aligned.append(a)
        if aligned:
            pfaces[p.name] = aligned
        if i % 10 == 0 or i == len(targets):
            print(f"[align] {i}/{len(targets)} people")
    if dropped:
        print(f"[warn] {dropped} faces lacked landmarks and were skipped")

    # --- custom morph of specific people -----------------------------------
    if args.people:
        group = {p.name: pfaces[p.name] for p in targets if p.name in pfaces}
        if not group:
            print("[error] no usable faces for the requested people.")
            return 1
        img = morph_simple(group) if args.simple else morph_delaunay(group, args.size)
        if args.out:
            out = Path(args.out)
        else:
            slug = "_".join(n.replace(" ", "-") for n in group)
            out = config.MORPHS_DIR / f"morph_{slug}.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img).save(out, "JPEG", quality=95)
        print(f"\n[done] morph of {', '.join(group)} "
              f"({len(group)} people) -> {out}")
        return 0

    # --- generation morph: the "next sibling" of a generation, by sex -------
    if args.generation is not None:
        g = args.generation
        by_sex: Dict[str, List[str]] = defaultdict(list)
        for p in targets:
            if p.name in pfaces:
                by_sex[p.sex].append(p.name)
        saved = []
        label_names = {"male": "brother", "female": "sister", "all": "sibling"}
        # Build male, female, and combined composites.
        by_sex["all"] = [n for p in targets if (n := p.name) in pfaces]
        print(f"\n=== generation {g} 'next sibling' morphs ===")
        for sex in ("male", "female", "all"):
            names = by_sex.get(sex, [])
            if len(names) < args.min_people:
                print(f"  gen{g}_{sex:<7} {len(names):>2} people  (skipped, "
                      f"< {args.min_people})")
                continue
            group = {n: pfaces[n] for n in names}
            img = morph_simple(group) if args.simple else morph_delaunay(group, args.size)
            out = config.MORPHS_DIR / f"gen{g}_next_{label_names[sex]}.jpg"
            Image.fromarray(img).save(out, "JPEG", quality=95)
            saved.append((f"gen{g} {label_names[sex]} (n={len(names)})", out))
            print(f"  the {len(names)+1}th {label_names[sex]:<8} "
                  f"(avg of {len(names)}) -> {out.name}")
        if saved:
            sheet = contact_sheet(saved, args.size, cols=len(saved))
            sp = config.MORPHS_DIR / f"_gen{g}_next_sibling.jpg"
            sheet.save(sp, "JPEG", quality=95)
            print(f"[done] contact sheet -> {sp}")
        return 0

    # Assemble groups at the person level: Murty (by sex), optionally non-Murty.
    groups: Dict[tuple, List[str]] = defaultdict(list)
    for p in people:
        if p.name not in pfaces:
            continue
        if p.is_murty:
            side = "murty"
        elif args.include_none:
            side = "none"
        else:
            continue
        groups[(side, p.sex)].append(p.name)
        groups[(side, "all")].append(p.name)

    saved = []
    print("\n=== morph groups ===")
    for key in sorted(groups):
        side, sex = key
        names = groups[key]
        name = f"{side}_{sex}"
        if len(names) < args.min_people:
            print(f"  {name:<20} {len(names):>2} people  (skipped)")
            continue
        group = {n: pfaces[n] for n in names}
        img = morph_simple(group) if args.simple else morph_delaunay(group, args.size)
        out = config.MORPHS_DIR / f"{name}.jpg"
        Image.fromarray(img).save(out, "JPEG", quality=95)
        saved.append((f"{side}/{sex} (n={len(names)})", out))
        print(f"  {name:<20} {len(names):>2} people  -> {out.name}")

    if saved:
        sheet = contact_sheet(saved, args.size)
        sp = config.MORPHS_DIR / "_contact_sheet.jpg"
        sheet.save(sp, "JPEG", quality=95)
        print(f"\n[done] {len(saved)} morphs in {config.MORPHS_DIR}")
        print(f"[done] contact sheet -> {sp}")
    else:
        print("\n[warn] no groups had enough people; try --min-people 1.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
