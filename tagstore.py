"""Persistence layer for Stage 2 tagging.

Owns three on-disk artifacts and their in-memory mirrors:

  * manifest.csv  (read-only here)  -- the faces to tag, produced by Stage 1.
  * tags.csv                        -- one row per decided face.
  * people.json                     -- canonical person registry powering
                                       name autocomplete + attribute prefill.

Design choices:
  * A face is "decided" once it appears in tags.csv with any status
    (``tagged`` or ``skipped``). Only decided faces are removed from the queue.
  * ``people.json`` is authoritative for a person's is_murty / sex / branch,
    so those stay consistent across all of that person's faces (and feed the
    per-person weighting used downstream).
  * Writes are guarded by a lock and tags.csv is rewritten atomically from the
    in-memory model on every change, which keeps undo simple and the file
    always consistent.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import config

TAG_FIELDS = [
    "extracted_filename",
    "person_name",
    "murty_side",   # "maternal" | "paternal" | "none"
    "sex",
    "branch",
    "status",       # "tagged" | "skipped"
    "exclude",      # "true" = keep the tag but drop this face from the model
    "timestamp",
]

VALID_SEX = {"male", "female", "unknown"}
# Binary Murty membership. ("maternal"/"paternal" are legacy values kept only
# so old data reads as Murty; new tags use "murty"/"none".)
VALID_SIDE = {"murty", "none"}


def is_murty(side: str) -> bool:
    """A face counts as Murty if tagged murty (or legacy maternal/paternal)."""
    return side in {"murty", "maternal", "paternal"}


def normalize_side(side: str) -> str:
    """Fold legacy maternal/paternal into 'murty'; anything else -> 'none'."""
    if side in {"murty", "maternal", "paternal"}:
        return "murty"
    return "none"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write(path: Path, write_fn) -> None:
    """Write via a temp file + rename so the target is never half-written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as fh:
            write_fn(fh)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


class TagStore:
    def __init__(
        self,
        manifest_path: Path = None,
        tags_path: Path = None,
        people_path: Path = None,
    ):
        self.manifest_path = Path(manifest_path or config.MANIFEST_CSV)
        self.tags_path = Path(tags_path or config.TAGS_CSV)
        self.people_path = Path(people_path or config.PEOPLE_JSON)
        self._lock = threading.RLock()

        # Manifest: list of face rows (dicts), sorted largest-first so the
        # clearest faces get tagged first.
        self.manifest: List[dict] = self._load_manifest()
        self.manifest_by_name: Dict[str, dict] = {
            r["extracted_filename"]: r for r in self.manifest
        }
        # Ordered queue of face filenames, largest area first.
        self.queue: List[str] = [r["extracted_filename"] for r in self.manifest]

        # Decisions: filename -> tag row. Insertion order tracks tag history
        # (used for undo).
        self.tags: Dict[str, dict] = self._load_tags()
        # People registry: name -> {is_murty, sex, branch, count}.
        self.people: Dict[str, dict] = self._load_people()

    # --- loading ------------------------------------------------------------
    def _load_manifest(self) -> List[dict]:
        rows: List[dict] = []
        if not self.manifest_path.exists():
            return rows
        with self.manifest_path.open("r", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                try:
                    row["_area"] = int(row["face_width"]) * int(row["face_height"])
                except (KeyError, ValueError, TypeError):
                    row["_area"] = 0
                rows.append(row)
        rows.sort(key=lambda r: r["_area"], reverse=True)
        return rows

    def _load_tags(self) -> Dict[str, dict]:
        tags: Dict[str, dict] = {}
        if not self.tags_path.exists():
            return tags
        with self.tags_path.open("r", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                fn = row.get("extracted_filename")
                if not fn:
                    continue
                # Migrate old boolean is_murty schema -> murty_side.
                if "murty_side" not in row and "is_murty" in row:
                    val = (row.get("is_murty") or "").strip().lower()
                    row["murty_side"] = "murty" if val == "true" else (
                        "none" if val == "false" else "")
                # Fold legacy maternal/paternal -> murty (binary membership).
                if row.get("status") == "tagged" and row.get("murty_side") in (
                        "maternal", "paternal"):
                    row["murty_side"] = "murty"
                tags[fn] = row  # last write wins on duplicate filenames
        return tags

    def _load_people(self) -> Dict[str, dict]:
        if not self.people_path.exists():
            return {}
        try:
            with self.people_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                for entry in data.values():
                    if isinstance(entry, dict) and entry.get("murty_side") in (
                            "maternal", "paternal"):
                        entry["murty_side"] = "murty"  # fold legacy -> binary
                return data
        except (OSError, json.JSONDecodeError):
            pass
        return {}

    # --- persistence --------------------------------------------------------
    def _flush_tags(self) -> None:
        def write(fh):
            writer = csv.DictWriter(
                fh, fieldnames=TAG_FIELDS, extrasaction="ignore"
            )
            writer.writeheader()
            for row in self.tags.values():
                writer.writerow(row)

        _atomic_write(self.tags_path, write)

    def _flush_people(self) -> None:
        def write(fh):
            json.dump(self.people, fh, indent=2, sort_keys=True)

        _atomic_write(self.people_path, write)

    # --- queries ------------------------------------------------------------
    def next_face(self) -> Optional[dict]:
        """Return the largest still-undecided face whose crop exists on disk."""
        with self._lock:
            for fn in self.queue:
                if fn in self.tags:
                    continue
                if not (config.EXTRACTED_FACES_DIR / fn).exists():
                    continue
                return self.manifest_by_name[fn]
            return None

    def face_meta(self, filename: str) -> Optional[dict]:
        return self.manifest_by_name.get(filename)

    def progress(self) -> dict:
        with self._lock:
            tagged = sum(1 for r in self.tags.values() if r.get("status") == "tagged")
            skipped = sum(1 for r in self.tags.values() if r.get("status") == "skipped")
            total = len(self.manifest)
            return {
                "tagged": tagged,
                "skipped": skipped,
                "decided": tagged + skipped,
                "remaining": total - (tagged + skipped),
                "total": total,
            }

    def faces_by_person(self) -> Dict[str, List[dict]]:
        """Map each tagged person -> their faces (filename, exclude, area),
        largest first."""
        out: Dict[str, List[dict]] = {}
        for fn, row in self.tags.items():
            if row.get("status") != "tagged" or not row.get("person_name"):
                continue
            meta = self.manifest_by_name.get(fn)
            area = int(meta.get("_area", 0)) if meta else 0
            out.setdefault(row["person_name"], []).append({
                "filename": fn,
                "exclude": (row.get("exclude") == "true"),
                "area": area,
            })
        for faces in out.values():
            faces.sort(key=lambda f: f["area"], reverse=True)
        return out

    def representative_faces(self) -> Dict[str, str]:
        """Each person -> their largest NON-excluded face crop (for thumbnails)."""
        reps: Dict[str, str] = {}
        for name, faces in self.faces_by_person().items():
            included = [f for f in faces if not f["exclude"]]
            pick = (included or faces)[0]  # fall back to excluded if all excluded
            reps[name] = pick["filename"]
        return reps

    def set_face_exclude(self, filename: str, exclude: bool) -> bool:
        """Exclude/include a single face from the model (keeps the tag)."""
        with self._lock:
            row = self.tags.get(filename)
            if not row or row.get("status") != "tagged":
                return False
            row["exclude"] = "true" if exclude else ""
            self._flush_tags()
            return True

    def people_detail(self) -> List[dict]:
        """Full per-person records for the People management page."""
        reps = self.representative_faces()
        faces = self.faces_by_person()
        with self._lock:
            out = [
                {
                    "name": name,
                    "murty_side": normalize_side(p.get("murty_side", "none")),
                    "sex": p.get("sex", "unknown"),
                    "branch": p.get("branch", ""),
                    "count": int(p.get("count", 0)),
                    "generation": p.get("generation"),
                    "rep": reps.get(name),
                    "faces": faces.get(name, []),
                }
                for name, p in self.people.items()
            ]
        order = {"maternal": 0, "paternal": 1, "none": 2}
        out.sort(key=lambda x: (order.get(x["murty_side"], 3), x["name"]))
        return out

    def update_person(self, name: str, new_name: str = None,
                      murty_side: str = None, sex: str = None,
                      branch: str = None, generation="__keep__"):
        """Edit a person's info. Side/sex/branch propagate to all their tagged
        face rows (so Stage 3/4, which read tags.csv, stay consistent); rename
        rewrites person_name across tags.csv. Returns (ok, name_or_error)."""
        with self._lock:
            if name not in self.people:
                return (False, f"unknown person: {name}")

            target = name
            if new_name and new_name.strip() and new_name.strip() != name:
                nn = new_name.strip()
                if nn in self.people:
                    return (False, f"name already exists: {nn}")
                self.people[nn] = self.people.pop(name)
                for row in self.tags.values():
                    if row.get("person_name") == name:
                        row["person_name"] = nn
                target = nn

            p = self.people[target]
            if murty_side is not None:
                p["murty_side"] = normalize_side(murty_side)
            if sex is not None:
                p["sex"] = sex if sex in VALID_SEX else "unknown"
            if branch is not None:
                p["branch"] = branch.strip()
            if generation != "__keep__":
                if generation is None:
                    p.pop("generation", None)
                else:
                    p["generation"] = int(generation)

            # Propagate the person-level attributes to their tagged faces.
            for row in self.tags.values():
                if row.get("person_name") == target and row.get("status") == "tagged":
                    if murty_side is not None:
                        row["murty_side"] = p["murty_side"]
                    if sex is not None:
                        row["sex"] = p["sex"]
                    if branch is not None:
                        row["branch"] = p["branch"]

            self._flush_tags()
            self._flush_people()
            return (True, target)

    def merge_people(self, source: str, target: str):
        """Merge `source` into `target`: move all of source's faces to target,
        adopt target's side/sex/branch on them, sum counts, drop source.
        Returns (ok, target_or_error)."""
        with self._lock:
            if source not in self.people:
                return (False, f"unknown person: {source}")
            if target not in self.people:
                return (False, f"unknown person: {target}")
            if source == target:
                return (False, "source and target are the same person")

            tp = self.people[target]
            for row in self.tags.values():
                if row.get("person_name") == source:
                    row["person_name"] = target
                    if row.get("status") == "tagged":
                        row["murty_side"] = tp.get("murty_side", "none")
                        row["sex"] = tp.get("sex", "unknown")
                        row["branch"] = tp.get("branch", "")
            tp["count"] = int(tp.get("count", 0)) + int(
                self.people[source].get("count", 0))
            del self.people[source]

            self._flush_tags()
            self._flush_people()
            return (True, target)

    def set_generation(self, name: str, generation) -> bool:
        """Set (or clear, if None) a person's generation from the grandparents."""
        with self._lock:
            if name not in self.people:
                return False
            if generation is None or generation == "":
                self.people[name].pop("generation", None)
            else:
                self.people[name]["generation"] = int(generation)
            self._flush_people()
            return True

    def people_list(self) -> List[dict]:
        """People sorted by tag count (most-used names first for autocomplete)."""
        with self._lock:
            items = [
                {
                    "name": name,
                    "murty_side": p.get("murty_side", "none"),
                    "sex": p.get("sex", "unknown"),
                    "branch": p.get("branch", ""),
                    "count": int(p.get("count", 0)),
                    "generation": p.get("generation"),
                }
                for name, p in self.people.items()
            ]
        items.sort(key=lambda x: x["count"], reverse=True)
        return items

    # --- mutations ----------------------------------------------------------
    def tag(
        self,
        filename: str,
        person_name: str,
        murty_side: str,
        sex: str,
        branch: str,
    ) -> None:
        person_name = (person_name or "").strip()
        branch = (branch or "").strip()
        sex = sex if sex in VALID_SEX else "unknown"
        murty_side = normalize_side(murty_side)
        if not person_name:
            raise ValueError("person_name is required to tag a face")
        if filename not in self.manifest_by_name:
            raise KeyError(f"unknown face: {filename}")

        with self._lock:
            # If this person was tagged before under a different filename,
            # decrement their old count so re-tagging this face doesn't inflate.
            prev = self.tags.get(filename)
            if prev and prev.get("status") == "tagged" and prev.get("person_name"):
                self._decr_person(prev["person_name"])

            self.tags[filename] = {
                "extracted_filename": filename,
                "person_name": person_name,
                "murty_side": murty_side,
                "sex": sex,
                "branch": branch,
                "status": "tagged",
                "exclude": prev.get("exclude", "") if prev else "",
                "timestamp": _now(),
            }
            # Upsert the person registry (authoritative attributes).
            p = self.people.get(person_name, {"count": 0})
            p["murty_side"] = murty_side
            p["sex"] = sex
            p["branch"] = branch
            p["count"] = int(p.get("count", 0)) + 1
            self.people[person_name] = p

            self._flush_tags()
            self._flush_people()

    def skip(self, filename: str) -> None:
        if filename not in self.manifest_by_name:
            raise KeyError(f"unknown face: {filename}")
        with self._lock:
            prev = self.tags.get(filename)
            if prev and prev.get("status") == "tagged" and prev.get("person_name"):
                self._decr_person(prev["person_name"])
            self.tags[filename] = {
                "extracted_filename": filename,
                "person_name": "",
                "murty_side": "",
                "sex": "",
                "branch": "",
                "status": "skipped",
                "exclude": "",
                "timestamp": _now(),
            }
            self._flush_tags()

    def undo_last(self) -> Optional[str]:
        """Remove the most recent decision. Returns the filename undone."""
        with self._lock:
            if not self.tags:
                return None
            filename = next(reversed(self.tags))  # last inserted
            row = self.tags.pop(filename)
            if row.get("status") == "tagged" and row.get("person_name"):
                self._decr_person(row["person_name"])
            self._flush_tags()
            self._flush_people()
            return filename

    def _decr_person(self, name: str) -> None:
        p = self.people.get(name)
        if not p:
            return
        p["count"] = max(0, int(p.get("count", 0)) - 1)
        if p["count"] == 0:
            self.people.pop(name, None)
