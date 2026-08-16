# murty_faces

A small personal pipeline for scoring how much a new face "resembles" a tagged
reference family group (the maternal **Murty** side), starting from a folder of
un-cropped family photos with multiple people per image.

The pipeline runs in three stages, in order:

```
extract_faces.py  →  tag_app.py  →  build_model.py  →  score_face.py
   (Stage 1)          (Stage 2)        (Stage 3)          (Stage 3)
   detect/crop         tag faces      embed + build       score a new photo
                                         │
                                         └→  build_morph.py  (Stage 4)
                                             gender-split family morphs
```

> Status: **All four stages are built and validated on real photos.**

---

## Setup

### 1. Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Detector backend (default: insightface — no cmake needed)

The default detector is **insightface** (SCRFD). It was chosen after testing on
real photos: on group/family shots the lighter alternatives missed most faces
(e.g. a 7-person photo → 0 faces with mediapipe), while insightface found them
all. It installs from pure-pip wheels (no dlib, no cmake) and also produces the
512-d embeddings used in Stage 3.

- First run downloads the **buffalo_l** model pack (~280 MB) to
  `~/.insightface/models/` automatically.
- Tune recall vs. speed with `--det-size` (default 1024; try 1280+ for photos
  with small/distant faces).

**Optional alternative backends** (only if you want them):

| Backend | Install | Notes |
|---------|---------|-------|
| `mediapipe` | `pip install mediapipe` | Pure-pip. Fast, but **weak on group photos** — good only for close single faces. |
| `face_recognition` | needs **cmake** + C++ toolchain | dlib-based. macOS: `brew install cmake`; Ubuntu: `sudo apt install cmake build-essential`; Windows: use a prebuilt dlib wheel. On Python 3.13 wheels can lag — prefer insightface. |

```bash
python extract_faces.py                       # insightface (default)
python extract_faces.py --detector mediapipe  # optional fallback
```

### 3. iPhone photos (HEIC)

iPhone photos are usually `.heic`. Support comes from `pillow-heif` (already in
`requirements.txt`). If it's missing, HEIC files are skipped with a warning.

### 4. Configuration

All paths and defaults live in `config.py` and can be overridden via
environment variables or a local `.env` file (copy `.env.example` → `.env`).
Nothing is hardcoded in the scripts, so the photo library can move/grow.

---

## Stage 1 — Face extraction (`extract_faces.py`)

Detects every face in every photo under `data/raw_photos/` (recursively),
saves a padded crop per face, and records a manifest row.

```bash
# 1. Drop your photos into data/raw_photos/ (jpg/png/heic, any size, any
#    number of people, subfolders are fine).

# 2. Extract faces (default: insightface / SCRFD):
python extract_faces.py

# Useful variants:
python extract_faces.py --det-size 1280    # find smaller faces (slower)
python extract_faces.py --min-size 50      # keep smaller crops (default 60)
python extract_faces.py --padding 0.3      # looser crops
python extract_faces.py --detector mediapipe   # optional lighter backend
python extract_faces.py --force            # reprocess everything
```

**What it does**

- Crops each face with ~25% padding (`--padding`) so later alignment isn't too
  tight. Output: `data/extracted_faces/{stem}_{hash}_face{n}.jpg`
  (a short path hash prevents collisions between same-named photos in
  different subfolders).
- Writes `data/extracted_faces/manifest.csv` with one row per crop:
  `extracted_filename, source_photo, left, top, right, bottom, confidence,
  face_width, face_height, detector, timestamp`.
  (Confidence is populated by the insightface + mediapipe backends;
  `face_recognition`
  doesn't expose one, so it's blank there.)
- **Skips faces below `--min-size` (default 60×60px)** and logs each skip
  (`[skip-small] ...`) rather than dropping them silently.
- **Idempotent:** re-running skips photos already in the manifest. Use
  `--force` to reprocess everything.
- **Robust to bad input:** corrupt/truncated images and unreadable HEIC files
  are logged (`[skip] ...`) and the run continues.

---

## Stage 2 — Tagging (`tag_app.py`)

A keyboard-driven local Flask web UI. Serves one undecided face at a time
(largest/clearest first) shown inside its **source photo with the face boxed**
for context, and records five fields.

```bash
./.venv/bin/python tag_app.py            # opens http://127.0.0.1:5000
./.venv/bin/python tag_app.py --port 5001 --no-browser
```

**Fields per face**

| Field | Values | Notes |
|-------|--------|-------|
| person name | free text + autocomplete | powers per-person weighting downstream |
| murty_side | **murty / none** | Murty family, or not |
| sex | male / female / unknown | for the gender-split morph (Stage 4) |
| branch | free text (optional) | sub-clustering |
| status | tagged / skipped | **skip = unusable faces only** (blurry, stranger) |
| exclude | per-face flag | keep the tag but drop this face from the model |

**Non-Murty faces (`murty_side = none`) are tagged and kept**, not skipped —
they're the negative class the classifier needs and get ranked by
"most Murty-looking." Only genuinely unusable faces get skipped.

**Excluding faces:** on the People page, click any face thumbnail to exclude it
(sunglasses, heavy blur, bad angles). It stays tagged but is dropped from
embeddings, scores, and morphs — the reversible way to keep a person while
dropping their bad shots.

**Speed features**

- `people.json` is the canonical person registry: pick an existing name and it
  auto-fills that person's side / sex / branch (a person's attributes stay
  consistent across their faces). Most tags become "type name → Enter".
- Keyboard: `Enter` submit · `Alt+M/P/O` maternal/paternal/not-Murty ·
  `Alt+1/2/3` male/female/unknown · `Alt+S` skip · `Alt+Z` undo · `Alt+N`
  focus name.
- Live progress bar; **resumable** — always reopens at the next undecided face.
- **People page** (top-right link): manage every tagged person and set each
  one's **generation** from the grandparents (drives Stage 3 weighting).

**Outputs**

- `data/tags.csv`: `extracted_filename, person_name, murty_side, sex, branch,
  status, timestamp`.
- `data/people.json`: `{name: {murty_side, sex, branch, count}}`.

## Stage 3 — Embedding + scoring (`build_model.py`, `score_face.py`)

Embeds every tagged face (512-d insightface/ArcFace), builds the Murty model,
then scores new faces 0–100.

```bash
python build_model.py                 # embed tagged faces + build the model
python score_face.py --image cousin.jpg
python score_face.py --image group.jpg --method centroid
```

**`build_model.py`**
- Caches embeddings in `data/embeddings.npz` (only new crops are recomputed, so
  re-tagging doesn't force re-embedding).
- Builds centroids: overall **Murty**, **maternal**, **paternal**, and
  per-branch — each **per-person weighted** (a person in 40 photos counts once).
- **Centroid method** (default): cosine to the Murty centroid, calibrated to a
  0–100 % via a 1-D logistic fit on your tagged people (leave-one-out for the
  Murty side, so it isn't self-inflated).
- **Classifier method**: logistic regression on full embeddings — trained
  **only** if ≥ ~30 faces exist on *each* side of the Murty/non-Murty label
  (`--min-classifier`); otherwise it prints a warning and falls back to centroid.
- Prints a **"most Murty-looking non-Murty" leaderboard**.
- Saves `data/scoring_model.pkl`.

**Generational weighting (distance from the 2 grandparents)** — optional:
The easiest way is the tag app's **People page** (`tag_app.py` → "People &
generations"): each person has a generation dropdown (0 = grandparent, 1 =
parent, 2 = grandchild, …) with a thumbnail, saved to `people.json` instantly.
Then just rebuild:
```bash
python build_model.py                     # weights = generation_decay ** generation
python build_model.py --generation-decay 0.6
```
Closer relatives (lower generation) pull the centroid more; each generation
removed is downweighted (default ×0.5). Non-Murty and un-set people stay at
weight 1.0.

(Prefer editing a file? `python build_model.py --init-genealogy` scaffolds
`data/people_meta.json`; values there override the app.)

**`score_face.py --image <photo>`** detects every face in a new photo, prints
`% Murty` + which side it leans + nearest branch per face, and writes an
annotated copy to `data/scored/` (each face boxed, color-graded, labeled).

## Stage 4 — Gender-separated face morph (`build_morph.py`)

Averages tagged faces into composite "family faces", **split by sex within each
Murty side**, aligned via insightface landmarks and **per-person weighted**.

```bash
python build_morph.py                       # writes composites to data/morphs/
python build_morph.py --size 256 --min-people 3 --include-none
```
Outputs `maternal_female.jpg`, `paternal_male.jpg`, … plus side-only and
whole-family-by-sex composites and a `_contact_sheet.jpg` tiling them all.

---

## Project layout

```
murty_faces/
├── config.py            # all paths + tunables (env-overridable)
├── imaging.py           # image loading (HEIC, corrupt-file handling)
├── detectors.py         # insightface / mediapipe / face_recognition backends
├── models.py            # downloads/caches mediapipe Tasks model assets
├── embeddings.py        # insightface 512-d embeddings + landmarks (Stage 3/4)
├── extract_faces.py     # Stage 1
├── tagstore.py          # Stage 2 persistence (tags.csv, people.json)
├── tag_app.py           # Stage 2 Flask app
├── templates/index.html # Stage 2 UI
├── tagsdata.py          # loads tagged faces grouped per person (Stage 3/4)
├── scoring.py           # embedding -> Murty %% + side/branch (Stage 3)
├── build_model.py       # Stage 3: embed + build scoring model
├── score_face.py        # Stage 3: score a new photo
├── build_morph.py       # Stage 4: gender-separated morphs
├── requirements.txt
├── .env.example
└── data/
    ├── raw_photos/       # <- put your photos here
    ├── extracted_faces/  # crops + manifest.csv (generated)
    ├── models/           # downloaded detector/landmarker models
    ├── tags.csv          # Stage 2 output (generated)
    └── people.json       # Stage 2 person registry (generated)
```
