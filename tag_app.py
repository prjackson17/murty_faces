#!/usr/bin/env python3
"""Stage 2: local web UI for tagging extracted faces.

Run:
    python tag_app.py              # (or ./.venv/bin/python tag_app.py)

Opens a keyboard-driven single-page app on http://127.0.0.1:5000 that serves
one undecided face at a time (largest/clearest first), shows it in the context
of its source photo (with the face boxed), and records five fields:
person name, is_murty, sex, branch, and a skip/flag status. Resumable: it
always resumes at the next undecided face.
"""

from __future__ import annotations

import argparse
import io
import os
import threading
import webbrowser

import numpy as np
from flask import Flask, jsonify, request, send_from_directory, render_template
from PIL import Image, ImageDraw

import config
from imaging import ImageLoadError, load_rgb
from tagstore import TagStore

app = Flask(__name__)
store: TagStore = None  # initialized in main()

# Max width for the context (source-photo) preview.
CONTEXT_MAX_W = 720


def _face_payload(meta: dict) -> dict:
    """Build the JSON describing one face for the client."""
    fn = meta["extracted_filename"]
    return {
        "filename": fn,
        "source_photo": meta.get("source_photo", ""),
        "crop_url": f"/crop/{fn}",
        "context_url": f"/context/{fn}",
        "face_width": meta.get("face_width", ""),
        "face_height": meta.get("face_height", ""),
        "confidence": meta.get("confidence", ""),
    }


def _next_payload() -> dict:
    meta = store.next_face()
    return {
        "face": _face_payload(meta) if meta else None,
        "done": meta is None,
        "progress": store.progress(),
        "people": store.people_list(),
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/next")
def api_next():
    return jsonify(_next_payload())


@app.route("/people")
def people_page():
    return render_template("people.html")


@app.route("/api/people_detail")
def api_people_detail():
    people = store.people_detail()
    for p in people:
        p["crop_url"] = f"/crop/{p['rep']}" if p.get("rep") else None
        for f in p.get("faces", []):
            f["crop_url"] = f"/crop/{f['filename']}"
    return jsonify({"people": people})


@app.route("/api/face_exclude", methods=["POST"])
def api_face_exclude():
    data = request.get_json(force=True, silent=True) or {}
    fn = data.get("filename", "")
    exclude = bool(data.get("exclude", False))
    if not store.set_face_exclude(fn, exclude):
        return jsonify({"ok": False, "error": f"unknown face: {fn}"}), 400
    return jsonify({"ok": True, "filename": fn, "exclude": exclude})


@app.route("/api/generation", methods=["POST"])
def api_generation():
    data = request.get_json(force=True, silent=True) or {}
    name = data.get("name", "")
    gen = data.get("generation", None)
    try:
        gen_val = None if gen in (None, "", "null") else int(gen)
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "generation must be an integer"}), 400
    if not store.set_generation(name, gen_val):
        return jsonify({"ok": False, "error": f"unknown person: {name}"}), 400
    return jsonify({"ok": True, "name": name, "generation": gen_val})


@app.route("/api/update_person", methods=["POST"])
def api_update_person():
    data = request.get_json(force=True, silent=True) or {}
    name = data.get("name", "")
    # Only forward keys the client actually sent, so we don't clobber fields.
    kwargs = {}
    if "new_name" in data:
        kwargs["new_name"] = data["new_name"]
    for k in ("murty_side", "sex", "branch"):
        if k in data:
            kwargs[k] = data[k]
    if "generation" in data:
        g = data["generation"]
        try:
            kwargs["generation"] = None if g in (None, "", "null") else int(g)
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "generation must be an integer"}), 400
    ok, result = store.update_person(name, **kwargs)
    if not ok:
        return jsonify({"ok": False, "error": result}), 400
    return jsonify({"ok": True, "name": result})


@app.route("/crop/<path:filename>")
def crop(filename):
    return send_from_directory(config.EXTRACTED_FACES_DIR, filename)


@app.route("/context/<path:filename>")
def context(filename):
    """Return the source photo scaled down with this face's box highlighted."""
    meta = store.face_meta(filename)
    if not meta:
        return ("unknown face", 404)

    source = config.RAW_PHOTOS_DIR / meta["source_photo"]
    try:
        rgb = load_rgb(source)
    except ImageLoadError:
        # Fall back to the crop itself if the original can't be read.
        return send_from_directory(config.EXTRACTED_FACES_DIR, filename)

    img = Image.fromarray(rgb).convert("RGB")
    try:
        left, top, right, bottom = (
            int(meta["left"]), int(meta["top"]),
            int(meta["right"]), int(meta["bottom"]),
        )
        draw = ImageDraw.Draw(img)
        w = max(3, img.width // 250)
        draw.rectangle([left, top, right, bottom], outline=(50, 255, 90), width=w)
    except (KeyError, ValueError):
        pass

    if img.width > CONTEXT_MAX_W:
        ratio = CONTEXT_MAX_W / img.width
        img = img.resize((CONTEXT_MAX_W, int(img.height * ratio)))

    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    buf.seek(0)
    return app.response_class(buf.getvalue(), mimetype="image/jpeg")


@app.route("/api/tag", methods=["POST"])
def api_tag():
    data = request.get_json(force=True, silent=True) or {}
    try:
        store.tag(
            filename=data.get("filename", ""),
            person_name=data.get("person_name", ""),
            murty_side=data.get("murty_side", "none"),
            sex=data.get("sex", "unknown"),
            branch=data.get("branch", ""),
        )
    except (ValueError, KeyError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True, **_next_payload()})


@app.route("/api/skip", methods=["POST"])
def api_skip():
    data = request.get_json(force=True, silent=True) or {}
    try:
        store.skip(data.get("filename", ""))
    except KeyError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True, **_next_payload()})


@app.route("/api/undo", methods=["POST"])
def api_undo():
    undone = store.undo_last()
    return jsonify({"ok": True, "undone": undone, **_next_payload()})


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default=os.environ.get("MF_TAG_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int,
                   default=int(os.environ.get("MF_TAG_PORT", "5000")))
    p.add_argument("--no-browser", action="store_true",
                   help="Don't auto-open a browser tab.")
    return p


def main() -> int:
    global store
    args = build_arg_parser().parse_args()

    config.ensure_dirs()
    if not config.MANIFEST_CSV.exists():
        print(f"[error] no manifest at {config.MANIFEST_CSV}")
        print("        Run Stage 1 first: python extract_faces.py --detector mediapipe")
        return 1

    store = TagStore()
    prog = store.progress()
    if prog["total"] == 0:
        print("[error] manifest has 0 faces. Run Stage 1 on some photos first.")
        return 1

    print(f"[info] {prog['decided']}/{prog['total']} already decided "
          f"({prog['tagged']} tagged, {prog['skipped']} skipped)")
    url = f"http://{args.host}:{args.port}/"
    print(f"[info] tagging UI at {url}  (Ctrl+C to stop)")

    if not args.no_browser:
        # Open the browser shortly after the server starts.
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    # Reloader off so the browser-open timer + store aren't double-initialized.
    app.run(host=args.host, port=args.port, debug=False, use_reloader=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
