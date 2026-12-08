"""What is on the slide (OCR) and what the teacher says (speech recognition)."""

from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def _ocr_reader():
    import easyocr
    return easyocr.Reader(["ru", "en"], gpu=False, verbose=False)


def read_slide_lines(image_path: str, min_conf: float = 0.4) -> list[str]:
    """Text pieces on a keyframe, top to bottom, keeping only confident detections."""
    found = _ocr_reader().readtext(image_path)
    found = [(box, text, conf) for box, text, conf in found if conf >= min_conf]
    found.sort(key=lambda r: (round(r[0][0][1] / 40), r[0][0][0]))  # rows, then left to right
    return [text.strip() for _, text, _ in found if text.strip()]


def drop_overlay(lines_per_frame: list[list[str]], share: float = 0.6) -> list[list[str]]:
    """Remove text that sits on most keyframes (presenter name, logo, progress tabs).

    Such overlay text is the same for every part of the lesson, so it only adds
    noise to search. A piece counts as overlay when it appears on at least
    `share` of the keyframes (case-insensitive)."""
    n = len(lines_per_frame)
    if n < 3:
        return lines_per_frame
    counts: dict[str, int] = {}
    for lines in lines_per_frame:
        for key in {l.lower() for l in lines}:
            counts[key] = counts.get(key, 0) + 1
    overlay = {k for k, c in counts.items() if c / n >= share}
    return [[l for l in lines if l.lower() not in overlay] for lines in lines_per_frame]


@lru_cache(maxsize=1)
def _whisper(model_size: str):
    from faster_whisper import WhisperModel
    return WhisperModel(model_size, device="cpu", compute_type="int8")


def transcribe(video_path: str, language: str | None = "ru", model_size: str = "small") -> list[dict]:
    """Speech segments with start/end in seconds."""
    segments, _info = _whisper(model_size).transcribe(video_path, language=language, vad_filter=True)
    return [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()} for s in segments]


def speech_in(window: tuple[float, float], speech: list[dict]) -> str:
    """Speech whose midpoint falls inside the window."""
    lo, hi = window
    return " ".join(s["text"] for s in speech if lo <= (s["start"] + s["end"]) / 2 < hi)
