# sabaq-vision

Turn a video lesson into searchable parts: find where the slides change (computer vision), read the text on
each slide (OCR), transcribe what the teacher says (speech recognition), and search the lesson by meaning.
The answer comes back with a timestamp and a keyframe, so a student can jump straight to the right minute.

*Sabaq* means "lesson" in Kazakh.

![Keyframes found in the LLM lesson](results/llm_lesson_keyframes.jpg)
*The detector split a 77 s lesson into 7 parts and picked one readable keyframe per part.*

```
video ──► frames @5 fps ──► scene change detection ──► segments + keyframes
                                   │                          │
                          (OpenCV, no training)        OCR (EasyOCR ru/en)
audio ──► speech-to-text with timestamps (faster-whisper small) ──┘
                                                              │
                         chunk = slide text + speech of the segment
                                                              │
                 multilingual embeddings (paraphrase-multilingual-MiniLM-L12-v2)
                                                              │
                         question ──► top-k parts with time + keyframe
```

## Quick start

```bash
pip install -r requirements.txt
python -m sabaq index data/videos/llm_lesson.mp4 --out runs/llm_lesson
python -m sabaq search runs/llm_lesson "Почему рост метрики не означает, что ответы стали лучше?"
```

```
0.700  [50.0-60.6s]  keyframes/04_059.00.jpg
       slide: ГЛАВНЫЙ УРОК ДЛя СТУДЕНТОВ ещё не Рост метрики рост качества Протокол оценки заранее Ответ
       said:  И это главный урок для студентов. Рост метрики еще не значит рост качества. Поэтому проток
```

Other commands: `tune` (grid search on the tuning video), `eval-scenes`, `eval-search`. Tests: `python -m pytest -q`
(12 fast tests on synthetic frames, no models needed).

## How scene detection works

1. Sample 5 frames per second and shrink each to a 90×160 grayscale thumbnail.
2. For every moment, compare the frame 0.6 s before with the frame 0.6 s after (mean absolute difference).
   A whole-slide change gives a large score; small animations inside a slide do not.
3. Keep local peaks above a threshold, at least 3 s apart.
4. **Blank-dip cue.** A slide change fades through a near-empty frame, while a card swapping inside one slide keeps
   the title on screen. A peak is kept only if edge density drops below 0.7 × its local median within ±0.7 s.
   This cue removed both false positives on the tuning video.
5. Keyframe for each part: the frame with the most edges in the middle 80% of the part (a fully revealed slide).
6. Overlay text that appears on ≥60% of keyframes (presenter name, progress tabs) is removed before indexing.

## Evaluation

**Data.** Three vertical lessons (1080×1920, 65–77 s, Russian voice) that I made with HyperFrames.
Ground-truth scene boundaries are the exact scene start times from each project's `index.html`, so labels are not
hand-guessed. `data/labels/*.json`.

**Protocol.** Parameters were tuned on `vibe_lesson` only, frozen, then run once on the two held-out videos.
Search questions (`data/questions.json`) were written before the first retrieval run and paraphrase the lesson
instead of copying on-screen titles.

### Scene boundaries (tolerance ±1 s)

| Video | Role | Precision | Recall | F1 | Mean error |
|---|---|---|---|---|---|
| vibe_lesson | tuning | 1.00 | 1.00 | 1.00 | 0.37 s |
| llm_lesson | held-out | 1.00 | 1.00 | 1.00 | 0.32 s |
| dev_lesson | held-out | 1.00 | 1.00 | 1.00 | 0.43 s |

Without the blank-dip cue the best tuning-video F1 was 0.857 (2 false cuts on card swaps inside a slide).

### Search (15 questions, 5 per lesson)

| Metric | Score |
|---|---|
| hit@1 (correct part ranked first) | **0.53** |
| hit@3 (correct part in top 3) | **0.80** |

A hit means the midpoint of a returned part lies inside the gold interval. An earlier version counted any overlap,
which credited parts that only touched the gold interval for 0.1 s; fixing it lowered hit@1 from 0.67 to 0.53.

**Where it fails.** "Which projects did the author build?" returns the course-plan slide: both slides list many
items and the small multilingual model does not separate "my projects" from "course plan". Questions about the
first or last part of a lesson often land on the intro, which repeats the topic of the whole video.

## Limitations (read before trusting the numbers)

- All three videos share one visual style (same template, fades between scenes). Perfect boundary scores here do
  **not** show the detector works on screen recordings, camera footage or hard cuts without a fade; the blank-dip
  cue would need to be optional or replaced for hard cuts.
- The voice is text-to-speech, which is easier to transcribe than a real teacher.
- 15 questions is a small set; one question moves hit@1 by 7 points.
- EasyOCR has no Kazakh model, so Kazakh letters (ә, ғ, қ, ң, ө, ұ, ү, һ, і) are read as close Cyrillic ones.
  Whisper supports Kazakh speech; slide OCR for Kazakh is an open problem here.
- Everything runs on CPU: ~2 s for scenes, ~13 s for speech and ~40 s for OCR per minute of video.

## Next steps

- Real lessons with talking-head and screen-recording parts, labeled by hand; a hard-cut detector next to the fade cue.
- Kazakh slide OCR (fine-tune a recognizer or use a VLM on keyframes) and Kazakh speech with Whisper.
- Hybrid search (BM25 + embeddings) and a stronger multilingual embedding model; then an LLM that answers from the
  retrieved parts and cites the timestamp.

## Layout

```
sabaq/scenes.py     frame sampling, change signal, peak picking, blank-dip cue, keyframes
sabaq/content.py    OCR of keyframes, overlay removal, speech-to-text
sabaq/search.py     embeddings, ranking, index loading
sabaq/pipeline.py   video -> index.json + embeddings.npy + keyframes/
sabaq/evaluate.py   boundary P/R/F1 with tolerance, hit@k
data/labels/        ground-truth boundaries      data/questions.json   search questions
results/            scenes.json, search.json     tests/                unit tests
```
