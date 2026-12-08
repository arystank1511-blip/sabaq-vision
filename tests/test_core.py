"""Fast tests: no models, no video files. Synthetic frames stand in for a lesson."""

import numpy as np
import pytest

from sabaq import scenes
from sabaq.evaluate import hit_at_k, match_boundaries, overlaps
from sabaq.content import speech_in
from sabaq.search import chunk_text, rank

FPS = 5.0


def slide(seed: int, ink: bool = True) -> np.ndarray:
    """A 160x90 'slide': dark background with seeded bright text-like blocks."""
    img = np.full((160, 90), 0.1, dtype=np.float32)
    if ink:
        rng = np.random.default_rng(seed)
        for _ in range(12):
            y, x = rng.integers(10, 150), rng.integers(5, 70)
            img[y:y + 3, x:x + rng.integers(8, 20)] = 0.95
    return img


def make_frames(spec) -> scenes.Frames:
    """spec: list of (seconds, image) held for that long."""
    thumbs = []
    for secs, img in spec:
        thumbs += [img] * int(secs * FPS)
    n = len(thumbs)
    return scenes.Frames(np.arange(n) / FPS, np.stack(thumbs), FPS, n / FPS)


def lesson(card_swap: bool = False) -> scenes.Frames:
    """Three slides separated by short blank fades; optionally a card swap inside slide 2."""
    blank = slide(0, ink=False)
    second = [(3, slide(2)), (3, slide(22))] if card_swap else [(6, slide(2))]
    return make_frames([(6, slide(1)), (0.4, blank), *second, (0.4, blank), (6, slide(3))])


def test_finds_slide_changes_through_fades():
    b = scenes.detect_boundaries(lesson(), threshold=0.03, min_gap=3.0, dip_ratio=0.7)
    assert match_boundaries(b, [6.2, 12.6], tol=1.0)["f1"] == 1.0


def test_card_swap_without_fade_is_ignored_with_dip_cue():
    f = lesson(card_swap=True)
    without = scenes.detect_boundaries(f, threshold=0.03, min_gap=2.0, dip_ratio=None)
    with_dip = scenes.detect_boundaries(f, threshold=0.03, min_gap=2.0, dip_ratio=0.7)
    assert len(without) == 3          # the swap at ~9.4 s looks like a cut
    assert len(with_dip) == 2         # the blank-dip cue removes it


def test_static_video_has_no_boundaries():
    f = make_frames([(20, slide(5))])
    assert scenes.detect_boundaries(f, dip_ratio=0.7) == []


def test_keyframe_skips_blank_frames():
    f = lesson()
    segs = scenes.segments_from_boundaries(f, [6.2, 12.6])
    assert len(segs) == 3
    for s in segs:
        i = int(np.argmin(np.abs(f.times - s.keyframe_time)))
        assert scenes.edge_density(f.thumbs[i]) > 0


def test_pick_peaks_respects_min_gap():
    sig = np.array([0, .5, 0, .4, 0, 0, 0, 0, .6, 0], dtype=np.float32)
    t = np.arange(10, dtype=float)
    assert scenes.pick_peaks(sig, t, threshold=.1, min_gap=3) == [1.0, 8.0]


def test_match_boundaries_counts():
    r = match_boundaries([1.0, 5.2, 9.0], [1.3, 5.0], tol=0.5)
    assert (r["tp"], r["fp"], r["fn"]) == (2, 1, 0)
    assert r["precision"] == pytest.approx(0.667, abs=1e-3)
    assert r["extra"] == [9.0]


def test_match_is_one_to_one():
    r = match_boundaries([5.0, 5.1], [5.05], tol=1.0)
    assert (r["tp"], r["fp"]) == (1, 1)


def test_overlap_and_hits():
    assert overlaps((0, 5), (4, 8)) and not overlaps((0, 4), (4, 8))
    res = [{"start": 10, "end": 20}, {"start": 0, "end": 5}]
    assert not hit_at_k(res, [[1, 3]], 1) and hit_at_k(res, [[1, 3]], 2)
    # touching the gold interval is not enough: the midpoint must be inside it
    assert not hit_at_k([{"start": 50.0, "end": 60.6}], [[60.5, 70]], 1)


def test_speech_assigned_by_midpoint():
    speech = [{"start": 0, "end": 4, "text": "a"}, {"start": 5, "end": 9, "text": "b"}]
    assert speech_in((0, 6), speech) == "a"
    assert speech_in((6, 10), speech) == "b"


def test_rank_orders_by_cosine():
    chunks = [{"id": i} for i in range(3)]
    vecs = np.eye(3, dtype=np.float32)
    top = rank(np.array([0, 1, 0], dtype=np.float32), vecs, chunks, k=2)
    assert top[0]["id"] == 1 and top[0]["score"] == 1.0


def test_chunk_text_joins_slide_and_speech():
    assert chunk_text({"slide_text": "QLoRA", "speech": "адаптеры"}) == "QLoRA. адаптеры"
    assert chunk_text({"slide_text": "", "speech": ""}) == ""


def test_drop_overlay_removes_text_on_most_frames():
    from sabaq.content import drop_overlay
    frames = [["Арыстан", "Данные", "310"], ["Арыстан", "QLoRA"], ["арыстан", "Evals"], ["Финал"]]
    assert drop_overlay(frames) == [["Данные", "310"], ["QLoRA"], ["Evals"], ["Финал"]]
