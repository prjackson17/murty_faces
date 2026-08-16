#!/usr/bin/env python3
"""Stage 1: detect and extract faces from raw family photos.

Walks a directory of raw photos (any size, any number of people, mixed
formats incl. HEIC), detects every face, and saves a padded crop per face
plus a manifest row. Designed to run repeatedly as the library grows:
already-processed source photos are skipped unless --force is passed.

Example:
    python extract_faces.py
    python extract_faces.py --detector mediapipe --min-size 80
    python extract_faces.py --force
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Set

from PIL import Image

import config
from detectors import Detection, get_detector
from imaging import ImageLoadError, heif_available, load_rgb

MANIFEST_FIELDS = [
    "extracted_filename",
    "source_photo",
    "left",
    "top",
    "right",
    "bottom",
    "confidence",
    "face_width",
    "face_height",
    "detector",
    "timestamp",
]


def find_photos(raw_dir: Path) -> List[Path]:
    """Return all supported image files under raw_dir (recursively), sorted."""
    photos = [
        p
        for p in sorted(raw_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in config.SUPPORTED_IMAGE_EXTS
    ]
    return photos


def load_processed_sources(manifest_path: Path) -> Set[str]:
    """Read the set of source photos already recorded in the manifest."""
    if not manifest_path.exists():
        return set()
    processed: Set[str] = set()
    try:
        with manifest_path.open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if row.get("source_photo"):
                    processed.add(row["source_photo"])
    except (OSError, csv.Error) as exc:
        print(f"[warn] could not read existing manifest ({exc}); starting fresh")
    return processed


def pad_and_clamp(det: Detection, img_w: int, img_h: int, padding: float):
    """Expand a detection box by `padding` on each side, clamped to the image."""
    pad_x = int(round(det.width * padding))
    pad_y = int(round(det.height * padding))
    left = max(0, det.left - pad_x)
    top = max(0, det.top - pad_y)
    right = min(img_w, det.right + pad_x)
    bottom = min(img_h, det.bottom + pad_y)
    return left, top, right, bottom


def make_crop_name(source: Path, index: int) -> str:
    """Build a collision-resistant crop filename: {stem}_face{n}.jpg.

    A short hash of the source's relative path is appended so two photos that
    share a filename in different subfolders don't overwrite each other.
    """
    import hashlib

    digest = hashlib.sha1(str(source).encode("utf-8")).hexdigest()[:6]
    return f"{source.stem}_{digest}_face{index}.jpg"


def process_photo(
    photo: Path,
    raw_dir: Path,
    out_dir: Path,
    detector,
    min_size: int,
    padding: float,
    writer: csv.DictWriter,
) -> dict:
    """Detect + crop faces for one photo. Returns per-photo counters."""
    stats = {"faces": 0, "skipped_small": 0, "error": False}
    rel_source = str(photo.relative_to(raw_dir))

    try:
        rgb = load_rgb(photo)
    except ImageLoadError as exc:
        print(f"[skip] {exc}")
        stats["error"] = True
        return stats

    img_h, img_w = rgb.shape[:2]

    try:
        detections = detector.detect(rgb)
    except Exception as exc:  # detection can fail on odd inputs; don't abort run
        print(f"[skip] {photo.name}: detection failed ({exc})")
        stats["error"] = True
        return stats

    if not detections:
        print(f"[info] {rel_source}: no faces detected")
        return stats

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    kept = 0
    for det in detections:
        if det.width < min_size or det.height < min_size:
            stats["skipped_small"] += 1
            print(
                f"[skip-small] {rel_source}: face {det.width}x{det.height}px "
                f"below min {min_size}px at "
                f"(l={det.left},t={det.top},r={det.right},b={det.bottom})"
            )
            continue

        left, top, right, bottom = pad_and_clamp(det, img_w, img_h, padding)
        crop = Image.fromarray(rgb[top:bottom, left:right])
        crop_name = make_crop_name(photo.relative_to(raw_dir), kept)
        crop_path = out_dir / crop_name
        try:
            crop.save(crop_path, "JPEG", quality=95)
        except OSError as exc:
            print(f"[warn] {rel_source}: failed to save crop ({exc})")
            continue

        writer.writerow(
            {
                "extracted_filename": crop_name,
                "source_photo": rel_source,
                "left": det.left,
                "top": det.top,
                "right": det.right,
                "bottom": det.bottom,
                "confidence": "" if det.confidence is None else f"{det.confidence:.4f}",
                "face_width": det.width,
                "face_height": det.height,
                "detector": detector.name,
                "timestamp": now,
            }
        )
        kept += 1
        stats["faces"] += 1

    return stats


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--detector", default=config.DEFAULT_DETECTOR,
                   choices=["insightface", "mediapipe", "face_recognition"],
                   help="Detection backend (default: %(default)s). insightface "
                        "is best for group photos.")
    p.add_argument("--det-size", type=int, default=config.INSIGHTFACE_DET_SIZE,
                   help="insightface detection size; higher finds smaller faces "
                        "but is slower (default: %(default)s).")
    p.add_argument("--fr-model", default="hog", choices=["hog", "cnn"],
                   help="face_recognition model: hog (fast) or cnn (accurate). "
                        "Ignored for other backends.")
    p.add_argument("--upsample", type=int, default=1,
                   help="face_recognition upsample count; higher finds smaller "
                        "faces but is slower (default: 1).")
    p.add_argument("--min-size", type=int, default=config.MIN_FACE_SIZE,
                   help="Minimum face width/height in pixels (default: %(default)s).")
    p.add_argument("--padding", type=float, default=config.CROP_PADDING,
                   help="Fractional padding around each face box (default: %(default)s).")
    p.add_argument("--raw-dir", default=str(config.RAW_PHOTOS_DIR),
                   help="Input photo directory (default: %(default)s).")
    p.add_argument("--out-dir", default=str(config.EXTRACTED_FACES_DIR),
                   help="Output crop directory (default: %(default)s).")
    p.add_argument("--force", action="store_true",
                   help="Reprocess all photos, ignoring the existing manifest.")
    return p


def main(argv: List[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    raw_dir = Path(args.raw_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    manifest_path = out_dir / "manifest.csv"

    if not raw_dir.exists():
        print(f"[error] raw photo directory does not exist: {raw_dir}")
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build the detector up front so config errors (missing dlib etc.) surface
    # before we start walking the library.
    detector_kwargs = {}
    if args.detector == "face_recognition":
        detector_kwargs = {"model": args.fr_model, "upsample": args.upsample}
    elif args.detector == "insightface":
        detector_kwargs = {"model": config.INSIGHTFACE_MODEL,
                           "det_size": args.det_size}
    try:
        detector = get_detector(args.detector, **detector_kwargs)
    except RuntimeError as exc:
        print(f"[error] {exc}")
        return 1

    photos = find_photos(raw_dir)
    if not photos:
        print(f"[info] no supported images found under {raw_dir}")
        print(f"       supported extensions: "
              f"{', '.join(sorted(config.SUPPORTED_IMAGE_EXTS))}")
        return 0

    heic_present = any(p.suffix.lower() in {".heic", ".heif"} for p in photos)
    if heic_present and not heif_available():
        print("[warn] HEIC/HEIF photos found but pillow-heif is not installed; "
              "those files will be skipped. Install with: pip install pillow-heif")

    if args.force and manifest_path.exists():
        manifest_path.unlink()
        print("[info] --force: cleared existing manifest, reprocessing all photos")

    processed = load_processed_sources(manifest_path)
    to_process = [
        p for p in photos if str(p.relative_to(raw_dir)) not in processed
    ]
    skipped_already = len(photos) - len(to_process)

    print(f"[info] detector={detector.name} | {len(photos)} photos found | "
          f"{skipped_already} already processed | {len(to_process)} to process")
    if not to_process:
        print("[info] nothing to do (use --force to reprocess).")
        return 0

    # Append mode + per-photo flush keeps the manifest crash-safe on big runs.
    new_file = not manifest_path.exists() or manifest_path.stat().st_size == 0
    totals = {"faces": 0, "skipped_small": 0, "errors": 0, "photos": 0}

    with manifest_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        if new_file:
            writer.writeheader()

        for i, photo in enumerate(to_process, 1):
            print(f"[{i}/{len(to_process)}] {photo.relative_to(raw_dir)}")
            stats = process_photo(
                photo, raw_dir, out_dir, detector,
                args.min_size, args.padding, writer,
            )
            fh.flush()
            totals["faces"] += stats["faces"]
            totals["skipped_small"] += stats["skipped_small"]
            totals["errors"] += 1 if stats["error"] else 0
            totals["photos"] += 1

    print("\n=== Stage 1 summary ===")
    print(f"  photos processed : {totals['photos']}")
    print(f"  faces extracted  : {totals['faces']}")
    print(f"  skipped (small)  : {totals['skipped_small']}")
    print(f"  read/detect errs : {totals['errors']}")
    print(f"  manifest         : {manifest_path}")
    print(f"  crops            : {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
