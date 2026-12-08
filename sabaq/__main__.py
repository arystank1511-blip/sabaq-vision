"""Command line: index, search, tune, eval-scenes, eval-search."""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "data" / "labels"
VIDEOS = ROOT / "data" / "videos"
TUNE_ON = ["vibe_lesson"]
HELD_OUT = ["llm_lesson", "dev_lesson"]


def _labels(name: str) -> dict:
    return json.loads((LABELS / f"{name}.json").read_text(encoding="utf-8"))


def cmd_index(a):
    from .pipeline import index_video
    idx = index_video(a.video, a.out, ocr=not a.no_ocr, asr=not a.no_asr, language=a.language)
    print(f"{len(idx['chunks'])} chunks, boundaries {idx['boundaries']}, timings {idx['timings']}")
    for c in idx["chunks"]:
        print(f"[{c['start']:6.2f}-{c['end']:6.2f}] {c['slide_text'][:70]!r}")


def cmd_search(a):
    from .search import search
    for r in search(a.index, a.query, a.k):
        print(f"{r['score']:.3f}  [{r['start']:.1f}-{r['end']:.1f}s]  {r['keyframe']}")
        print(f"       slide: {r['slide_text'][:90]}")
        print(f"       said:  {r['speech'][:90]}")


def _scene_scores(names, params):
    from .evaluate import match_boundaries
    from .scenes import detect_boundaries, sample_frames
    out = {}
    for n in names:
        lab = _labels(n)
        frames = sample_frames(str(VIDEOS / lab["video"]))
        out[n] = match_boundaries(detect_boundaries(frames, **params), lab["boundaries"], tol=1.0)
    return out


def cmd_tune(a):
    grid = {"window": [0.4, 0.6], "threshold": [0.02, 0.03, 0.05], "min_gap": [3.0, 4.0],
            "dip_ratio": [None, 0.5, 0.7, 0.85]}
    best = None
    for w, t, g, d in itertools.product(*grid.values()):
        p = {"window": w, "threshold": t, "min_gap": g, "dip_ratio": d}
        s = _scene_scores(TUNE_ON, p)[TUNE_ON[0]]
        print(p, "F1", s["f1"], "P", s["precision"], "R", s["recall"])
        if best is None or s["f1"] > best[1]["f1"]:
            best = (p, s)
    print("best on tuning video:", best[0], best[1])


def cmd_eval_scenes(a):
    from .pipeline import DEFAULTS
    res = _scene_scores(TUNE_ON + HELD_OUT, DEFAULTS)
    for n, s in res.items():
        tag = "tune" if n in TUNE_ON else "held-out"
        print(f"{n:12s} ({tag:8s}) P={s['precision']} R={s['recall']} F1={s['f1']} "
              f"err={s['mean_abs_error_s']}s missed={s['missed']} extra={s['extra']}")
    Path(ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "scenes.json").write_text(
        json.dumps({"params": DEFAULTS, "tolerance_s": 1.0, "results": res}, indent=1), encoding="utf-8")


def cmd_eval_search(a):
    from .evaluate import hit_at_k
    from .search import embed, load_index, rank
    qs = json.loads((ROOT / "data" / "questions.json").read_text(encoding="utf-8"))
    report, h1, h3, n = {}, 0, 0, 0
    for name, items in qs.items():
        if name.startswith("_"):
            continue
        chunks, vecs = load_index(ROOT / "runs" / name)
        rows = []
        for it in items:
            res = rank(embed([it["q"]])[0], vecs, chunks, 3)
            r1, r3 = hit_at_k(res, it["gold"], 1), hit_at_k(res, it["gold"], 3)
            h1 += r1; h3 += r3; n += 1
            rows.append({"q": it["q"], "hit@1": r1, "hit@3": r3,
                         "top": [[x["start"], x["end"], x["score"]] for x in res]})
            print(f"{'+' if r1 else ('~' if r3 else '-')} {name}: {it['q']}  -> "
                  f"{res[0]['start']:.1f}-{res[0]['end']:.1f}s")
        report[name] = rows
    summary = {"questions": n, "hit@1": round(h1 / n, 3), "hit@3": round(h3 / n, 3)}
    print(summary)
    Path(ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "search.json").write_text(
        json.dumps({"summary": summary, "details": report}, ensure_ascii=False, indent=1), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sabaq", description="Searchable video lessons: scenes, slide text, speech.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index"); p.add_argument("video"); p.add_argument("--out", required=True)
    p.add_argument("--no-ocr", action="store_true"); p.add_argument("--no-asr", action="store_true")
    p.add_argument("--language", default="ru"); p.set_defaults(f=cmd_index)
    p = sub.add_parser("search"); p.add_argument("index"); p.add_argument("query")
    p.add_argument("-k", type=int, default=3); p.set_defaults(f=cmd_search)
    sub.add_parser("tune").set_defaults(f=cmd_tune)
    sub.add_parser("eval-scenes").set_defaults(f=cmd_eval_scenes)
    sub.add_parser("eval-search").set_defaults(f=cmd_eval_search)
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    sys.exit(main())
