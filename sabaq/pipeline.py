"""Video lesson -> scenes -> keyframes -> slide text + speech -> searchable chunks."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import scenes
from .search import EMBED_MODEL, chunk_text, embed

# Tuned on vibe_lesson only (see `python -m sabaq tune`); the other videos are held out.
DEFAULTS = {"window": 0.6, "threshold": 0.03, "min_gap": 3.0, "dip_ratio": 0.7}


def index_video(video: str, out_dir: str, params: dict | None = None,
                ocr: bool = True, asr: bool = True, language: str = "ru") -> dict:
    from . import content

    p = {**DEFAULTS, **(params or {})}
    out = Path(out_dir)
    (out / "keyframes").mkdir(parents=True, exist_ok=True)
    timings = {}

    t0 = time.perf_counter()
    frames = scenes.sample_frames(video)
    bounds = scenes.detect_boundaries(frames, **p)
    segs = scenes.segments_from_boundaries(frames, bounds)
    timings["scenes_s"] = round(time.perf_counter() - t0, 1)

    t0 = time.perf_counter()
    speech_file = out / "speech.json"
    if asr and speech_file.exists():          # speech does not depend on scene params: reuse it
        speech = json.loads(speech_file.read_text(encoding="utf-8"))
    elif asr:
        speech = content.transcribe(video, language=language)
        speech_file.write_text(json.dumps(speech, ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        speech = []
    timings["asr_s"] = round(time.perf_counter() - t0, 1)

    t0 = time.perf_counter()
    for old in (out / "keyframes").glob("*.jpg"):
        old.unlink()
    keyframes, lines = [], []
    for i, s in enumerate(segs):
        kf = out / "keyframes" / f"{i:02d}_{s.keyframe_time:06.2f}.jpg"
        scenes.save_keyframe(video, s.keyframe_time, str(kf))
        keyframes.append(kf)
        lines.append(content.read_slide_lines(str(kf)) if ocr else [])
    lines = content.drop_overlay(lines)
    chunks = [{
        "id": i, "start": s.start, "end": s.end, "keyframe_time": s.keyframe_time,
        "keyframe": f"keyframes/{kf.name}",
        "slide_text": " ".join(ls),
        "speech": content.speech_in((s.start, s.end), speech),
    } for i, (s, kf, ls) in enumerate(zip(segs, keyframes, lines))]
    timings["ocr_s"] = round(time.perf_counter() - t0, 1)

    vecs = embed([chunk_text(c) or "(empty)" for c in chunks])
    np.save(out / "embeddings.npy", vecs)
    index = {"video": str(video), "duration": round(frames.duration, 2), "params": p,
             "boundaries": bounds, "embed_model": EMBED_MODEL, "timings": timings, "chunks": chunks}
    (out / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    return index
