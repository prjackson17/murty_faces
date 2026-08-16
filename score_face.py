#!/usr/bin/env python3
"""Stage 3b: score how "Murty" each face in a new photo looks.

Detects every face in the input image, embeds it, and prints a 0-100 Murty %%
per face plus which side (maternal/paternal) it leans and the nearest branch.
For multi-face inputs it also writes a copy of the image with each face boxed
and labeled with its score.

Example:
    python score_face.py --image ~/Downloads/cousin.jpg
    python score_face.py --image group.jpg --method centroid
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import config
from embeddings import FaceEmbedder
from imaging import ImageLoadError, load_rgb
from scoring import load_model, score_embedding


def _color_for(pct: float):
    """Green (high) -> yellow -> red (low)."""
    t = max(0.0, min(1.0, pct / 100.0))
    r = int(255 * (1 - t)) if t > 0.5 else 255
    g = 255 if t > 0.5 else int(255 * (t * 2))
    return (r if t <= 0.5 else int(255 * (1 - t) * 2), g if t <= 0.5 else 255, 60)


def _font(size: int):
    for name in ("Arial.ttf", "DejaVuSans-Bold.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def annotate(rgb, scored, out_path: Path):
    img = Image.fromarray(rgb).convert("RGB")
    draw = ImageDraw.Draw(img)
    fs = max(16, img.width // 45)
    font = _font(fs)
    lw = max(3, img.width // 350)
    for s in scored:
        x1, y1, x2, y2 = [int(v) for v in s["bbox"]]
        color = _color_for(s["pct"])
        draw.rectangle([x1, y1, x2, y2], outline=color, width=lw)
        label = f"{s['pct']:.0f}% Murty"
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ly = max(0, y1 - th - 6)
        draw.rectangle([x1, ly, x1 + tw + 8, ly + th + 6], fill=color)
        draw.text((x1 + 4, ly + 2), label, fill=(10, 10, 10), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, "JPEG", quality=92)
    return out_path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, help="Path to the photo to score.")
    ap.add_argument("--method", default="auto",
                    choices=["auto", "centroid", "classifier"],
                    help="Scoring method (default: auto = model's own method).")
    ap.add_argument("--det-size", type=int, default=config.INSIGHTFACE_DET_SIZE,
                    help="Detection size for the input photo (default: %(default)s).")
    ap.add_argument("--out", default=None, help="Output annotated image path.")
    ap.add_argument("--no-image", action="store_true",
                    help="Print scores only; don't write an annotated image.")
    args = ap.parse_args(argv)

    img_path = Path(args.image).expanduser()
    if not img_path.exists():
        print(f"[error] image not found: {img_path}")
        return 1

    try:
        model = load_model()
    except FileNotFoundError as exc:
        print(f"[error] {exc}")
        return 1

    try:
        rgb = load_rgb(img_path)
    except ImageLoadError as exc:
        print(f"[error] {exc}")
        return 1

    embedder = FaceEmbedder(det_size=args.det_size)
    faces = embedder.embed_image(rgb)
    if not faces:
        print("[info] no faces detected in the image.")
        return 0

    # Largest first for stable, readable output.
    faces.sort(key=lambda f: f.area, reverse=True)
    scored = []
    for f in faces:
        s = score_embedding(f.embedding, model, method=args.method)
        s["bbox"] = f.bbox
        scored.append(s)

    print(f"\n=== {len(scored)} face(s) in {img_path.name} "
          f"(method={scored[0]['basis']}) ===")
    for i, s in enumerate(scored, 1):
        line = f"  face {i}: {s['pct']:5.1f}% Murty"
        if s.get("branch"):
            line += f"  | nearest branch: {s['branch']} ({s['branch_cos']:.3f})"
        print(line)

    if not args.no_image:
        out = Path(args.out) if args.out else (
            config.SCORE_OUTPUT_DIR / f"{img_path.stem}_scored.jpg")
        saved = annotate(rgb, scored, out)
        print(f"\n[info] annotated image -> {saved}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
