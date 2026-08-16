"""Load tagged faces for Stage 3/4, grouped per person.

Reads tags.csv (Stage 2 output) and yields only usable, tagged faces whose
crop still exists on disk.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import config


@dataclass
class TaggedFace:
    filename: str
    person: str
    murty_side: str   # maternal | paternal | none
    sex: str          # male | female | unknown
    branch: str
    crop_path: Path

    @property
    def is_murty(self) -> bool:
        return self.murty_side in ("murty", "maternal", "paternal")


@dataclass
class Person:
    name: str
    murty_side: str
    sex: str
    branch: str
    faces: List[TaggedFace] = field(default_factory=list)

    @property
    def is_murty(self) -> bool:
        return self.murty_side in ("murty", "maternal", "paternal")


def load_tagged_faces(tags_path: Path = None) -> List[TaggedFace]:
    tags_path = Path(tags_path or config.TAGS_CSV)
    if not tags_path.exists():
        raise FileNotFoundError(
            f"No tags file at {tags_path}. Run Stage 2 (tag_app.py) first."
        )
    faces: List[TaggedFace] = []
    missing = 0
    with tags_path.open(newline="", encoding="utf-8") as fh:
        excluded = 0
        for row in csv.DictReader(fh):
            if row.get("status") != "tagged":
                continue
            if not row.get("person_name"):
                continue
            if row.get("exclude") == "true":   # dropped from the model on purpose
                excluded += 1
                continue
            crop = config.EXTRACTED_FACES_DIR / row["extracted_filename"]
            if not crop.exists():
                missing += 1
                continue
            side = row.get("murty_side", "none") or "none"
            side = "murty" if side in ("murty", "maternal", "paternal") else "none"
            faces.append(TaggedFace(
                filename=row["extracted_filename"],
                person=row["person_name"].strip(),
                murty_side=side,
                sex=row.get("sex", "unknown") or "unknown",
                branch=(row.get("branch") or "").strip(),
                crop_path=crop,
            ))
        if excluded:
            print(f"[info] {excluded} faces excluded from the model (exclude flag)")
    if missing:
        print(f"[warn] {missing} tagged crops referenced in tags.csv are missing "
              f"on disk; skipped.")
    return faces


def group_people(faces: List[TaggedFace]) -> List[Person]:
    """Group faces by person. A person's attributes come from their majority
    (really: last-seen) tag, matching the people.json 'canonical person' model."""
    by_name: Dict[str, Person] = {}
    for f in faces:
        p = by_name.get(f.person)
        if p is None:
            p = Person(f.person, f.murty_side, f.sex, f.branch)
            by_name[f.person] = p
        # Keep attributes consistent with the most recent face's tags.
        p.murty_side, p.sex, p.branch = f.murty_side, f.sex, f.branch
        p.faces.append(f)
    return list(by_name.values())
