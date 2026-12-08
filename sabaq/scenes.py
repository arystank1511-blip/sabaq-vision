"""Scene (slide) change detection and keyframe selection for lesson videos.

The detector samples the video at a fixed rate, turns each frame into a small
grayscale thumbnail and scores every moment by how different the picture is
`window` seconds before and after it. Lesson slides stay still for a while and
then change as a whole, so a real cut shows a large before/after difference,
while small animations inside a slide do not.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Frames:
    times: np.ndarray        # (n,) seconds
    thumbs: np.ndarray       # (n, h, w) float32 in [0, 1]
    fps: float               # sampling rate actually used
    duration: float


@dataclass
class Segment:
    start: float
    end: float
    keyframe_time: float


def sample_frames(path: str, sample_fps: float = 5.0, thumb_size=(90, 160)) -> Frames:
    """Read the video and keep `sample_fps` grayscale thumbnails per second."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(native_fps / sample_fps))
    times, thumbs = [], []
    idx = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, thumb_size, interpolation=cv2.INTER_AREA)
            thumbs.append(small.astype(np.float32) / 255.0)
            times.append(idx / native_fps)
        idx += 1
    cap.release()
    if not thumbs:
        raise ValueError(f"no frames decoded from {path}")
    return Frames(np.array(times), np.stack(thumbs), native_fps / step, (total or idx) / native_fps)


def change_signal(thumbs: np.ndarray, fps: float, window: float = 0.6) -> np.ndarray:
    """Mean absolute difference between the frame `window` s before and after each moment."""
    k = max(1, round(window * fps))
    n = len(thumbs)
    sig = np.zeros(n, dtype=np.float32)
    for i in range(n):
        a, b = max(0, i - k), min(n - 1, i + k)
        sig[i] = float(np.mean(np.abs(thumbs[b] - thumbs[a])))
    return sig


def pick_peaks(signal: np.ndarray, times: np.ndarray, threshold: float, min_gap: float) -> list[float]:
    """Local maxima above `threshold`, keeping the strongest one inside each `min_gap` window."""
    cand = [i for i in range(1, len(signal) - 1)
            if signal[i] >= threshold and signal[i] >= signal[i - 1] and signal[i] >= signal[i + 1]]
    cand.sort(key=lambda i: signal[i], reverse=True)
    kept: list[int] = []
    for i in cand:
        if all(abs(times[i] - times[j]) >= min_gap for j in kept):
            kept.append(i)
    return sorted(float(times[i]) for i in kept)


def has_blank_dip(frames: Frames, t: float, dip_ratio: float, near: float = 0.7, around: float = 3.0) -> bool:
    """True if the picture briefly empties near `t`: the lowest edge density within
    `near` seconds is below `dip_ratio` times the median edge density within `around`
    seconds. A whole-slide change fades through a near-empty frame; a card swap
    inside one slide keeps the title on screen and shows no such dip."""
    dens = frames.__dict__.setdefault("_dens", np.array([edge_density(x) for x in frames.thumbs]))
    close = np.abs(frames.times - t) <= near
    wide = np.abs(frames.times - t) <= around
    return bool(dens[close].min() < dip_ratio * np.median(dens[wide]))


def detect_boundaries(frames: Frames, window: float = 0.6, threshold: float = 0.03,
                      min_gap: float = 4.0, edge_margin: float = 1.0,
                      dip_ratio: float | None = None) -> list[float]:
    sig = change_signal(frames.thumbs, frames.fps, window)
    peaks = pick_peaks(sig, frames.times, threshold, min_gap)
    peaks = [t for t in peaks if edge_margin <= t <= frames.duration - edge_margin]
    if dip_ratio is not None:
        peaks = [t for t in peaks if has_blank_dip(frames, t, dip_ratio)]
    return peaks


def edge_density(thumb: np.ndarray) -> float:
    """Share of edge pixels: a fully revealed slide with text has the most edges."""
    img = (thumb * 255).astype(np.uint8)
    return float(np.mean(cv2.Canny(img, 60, 160) > 0))


def segments_from_boundaries(frames: Frames, boundaries: list[float]) -> list[Segment]:
    """Split the video at the boundaries and choose a readable keyframe for each part.

    The keyframe is the frame with the most edges in the middle 80% of the
    segment, which skips fade-ins and fade-outs at its ends.
    """
    edges = [0.0, *boundaries, frames.duration]
    segs = []
    for start, end in zip(edges[:-1], edges[1:]):
        lo, hi = start + 0.1 * (end - start), end - 0.1 * (end - start)
        idx = np.where((frames.times >= lo) & (frames.times <= hi))[0]
        if len(idx) == 0:
            idx = np.array([int(np.argmin(np.abs(frames.times - (start + end) / 2)))])
        best = max(idx, key=lambda i: edge_density(frames.thumbs[i]))
        segs.append(Segment(round(start, 2), round(end, 2), round(float(frames.times[best]), 2)))
    return segs


def save_keyframe(path: str, t: float, out_path: str) -> None:
    """Write the full-resolution frame at time `t` to `out_path`."""
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"cannot read frame at {t:.2f}s from {path}")
    cv2.imwrite(out_path, frame)
