# Micro-Expression & Emotion Transition Timeline

**Sentio Mind · POC Assignment · Project 6**

Video-based micro-expression detection engine that identifies sub-0.5s emotion flashes, computes suppression and emotional range scores, and generates offline interactive river chart reports.

---

## Quick Start

```bash
# 1. Install dependencies (requires Python 3.9–3.12)
pip install -r requirements.txt
pip install tf-keras  # needed for DeepFace with TensorFlow 2.16+

# 2. Download Chart.js for offline HTML (one-time)
python download_chartjs.py

# 3. Run the analysis
python solution.py video_sample_1.mov

# Outputs generated:
#   → emotion_timeline_output.json   (integration data for Sentio Mind)
#   → emotion_timeline.html          (open in any browser — works fully offline)
```

---

## Problem Statement

Sentio Mind gives one dominant emotion per frame. That is not enough. A student might flash genuine fear for 0.3 seconds before composing their face back to neutral. That micro-expression is invisible to single-frame analysis but it is an important stress signal.

This project builds the engine to detect and track those fleeting moments and turn them into a timeline that reveals what is really going on emotionally across a full session.

---

## Approach

The pipeline works in four stages:

**Stage 1 — Frame Sampling**
Video is downsampled to 8 fps. At this rate we capture enough temporal resolution to detect sub-0.5s events (minimum 4 frames per event window) without wasting compute on redundant similar frames.

**Stage 2 — Face Detection + Emotion Scoring**
Each sampled frame goes through Haar cascade face detection (largest face selected, padded crop) followed by DeepFace emotion analysis producing 7 probability scores on a 0–100 scale that sum to 100. When no face is detected, we interpolate from the last known frame to prevent timeline gaps.

**Stage 3 — Micro-Expression Detection**
A sliding window scans the frame series checking three conditions simultaneously: a non-neutral emotion spikes above 40%, the spike lasts under 0.5 seconds, and it is sandwiched between neutral states (≥50% neutral probability). Only events passing all three gates are recorded.

**Stage 4 — Scoring + Report Generation**
Two derived metrics (suppression score, emotional range) are computed. Everything is packaged into a self-contained HTML report with Chart.js bundled inline and a JSON file matching the integration schema exactly.

---

## Architecture

```
solution.py (single-file, all logic inline)
│
├── load_emotion_model()             → DeepFace / FER+ ONNX / neutral fallback
├── detect_primary_face(frame)       → Haar cascade, largest face, padded crop
├── analyse_emotion(crop, model)     → 7 emotions, 0-100 scale, sum = 100
├── detect_micro_expressions()       → sliding window, 3-condition gate
├── detect_transitions()             → dominant shifts held ≥ 0.5s
├── compute_suppression_score()      → micro_count / expression_events × 100
├── compute_emotional_range()        → (distinct/7)×100 + std×2
└── generate_emotion_timeline_html() → Chart.js inline, zero CDN
```

All function signatures match `emotion_timeline.py` template exactly. No stubs were renamed. Internal helpers (`_get_face_cascade`, `_load_chartjs_source`) are additions only.

---

## Micro-Expression Detection Algorithm

A micro-expression is a frame sequence where all three conditions are true simultaneously:

| # | Condition | Threshold | Rationale |
|---|-----------|-----------|-----------|
| 1 | Non-neutral emotion appears suddenly | probability > 40% | Filters noise — below 40% is within normal frame-to-frame variation |
| 2 | Burst lasts less than 0.5 seconds | < `ANALYSIS_FPS × 0.5` frames | Matches psychology literature on micro-expression duration |
| 3 | Preceded AND followed by neutral | neutral ≥ 50% | Confirms the flash was suppressed, not a sustained emotional shift |

### Detection Logic

1. Scan frame-by-frame looking for any non-neutral emotion exceeding 40%
2. When found, check backward — was the previous frame neutral (≥50%)?
3. Count consecutive frames where the emotion stays above threshold
4. Check forward — does the next frame after the burst return to neutral?
5. If burst duration < 0.5s and both neutral checks pass → record as micro-expression
6. Skip past the burst to avoid double-counting overlapping windows

---

## Scoring Formulas

### Suppression Score (0–100)

```
suppression_score = (micro_expression_count / total_expression_events) × 100
```

Where `total_expression_events` = number of frames where any non-neutral emotion exceeds 35%.

**What it means:** Measures how often emotional flashes get immediately suppressed back to neutral. A high score suggests the person is actively controlling their emotional display — a stress indicator in interview and assessment contexts.

### Emotional Range Score (0–100)

```
range_score = min(100, (distinct_emotions_over_30 / 7) × 100 + std(all_probs) × 2)
```

Where `distinct_emotions_over_30` = count of all 7 emotions appearing with probability > 30% in at least one frame, and `std` = standard deviation of all probability values across all frames.

**What it means:** Combines two signals — how many different emotions appear (diversity) and how much the probability distribution varies over time (volatility). A person showing only neutral scores low. Someone cycling through fear, happiness, and surprise scores high.

---

## Emotion Model

The pipeline uses a three-tier fallback strategy to ensure it runs in any environment:

| Priority | Model | When Used | Requirements |
|----------|-------|-----------|-------------|
| 1 | DeepFace | Default, best accuracy | `pip install deepface` + tensorflow |
| 2 | FER+ ONNX | DeepFace not installed | Only OpenCV needed + ONNX model file |
| 3 | Neutral baseline | No models available | Returns neutral=100, ensures pipeline never crashes |

### FER+ ONNX Setup (Optional Fallback)

```bash
mkdir -p models
wget https://github.com/opencv/opencv_zoo/raw/main/models/emotion_ferplus/emotion_ferplus_2022jan.onnx \
  -O models/emotion_ferplus.onnx
```

The FER+ branch processes 48×48 grayscale face crops through the ONNX network which outputs 8 classes (7 emotions + contempt). Contempt is dropped, remaining values are softmaxed and scaled to sum to 100.

---

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| Haar cascade over MediaPipe for face detection | Faster per-frame, no GPU required, sufficient for single-face close-up and medium shots specified in the assignment |
| Cascade cached globally via `_get_face_cascade()` | Avoids re-reading the XML classifier file on every frame — measurable speedup on 100+ frame videos |
| 0–100 probability scale throughout | Matches template specification exactly. DeepFace returns 0–100 natively, FER+ ONNX output is softmaxed and scaled to match |
| Frame interpolation for missing faces | Assignment hard rule. Copying last known emotions maintains timeline continuity critical for micro-expression detection across gaps |
| Chart.js over D3.js for visualization | Simpler API for stacked area charts, smaller bundle size (~200KB), and the custom plugin API made vertical dashed micro-expression lines straightforward to implement |
| Single-file solution.py | All logic inline, no import chain to debug, easy for evaluators to review. Helper modules from early development are not required |
| Custom Chart.js plugin for micro-expression markers | Built `microLinePlugin` that hooks into `afterDraw` to render red dashed vertical lines with emotion labels at each detected event timestamp |

---

## Edge Cases Handled

| Scenario | Handling |
|----------|----------|
| No face detected in frame | Interpolated from last known frame's emotions (never skipped) |
| No face in very first frame | Defaults to neutral=100, all others=0 |
| DeepFace analyse throws error on a frame | Caught with logging, falls through to neutral fallback for that frame |
| Zero total expression events | Suppression score returns 0 (avoids division by zero) |
| Empty frame series | Range score returns 0 |
| Chart.js cache file missing | Attempts automatic download; if offline, exits with clear curl command for manual download |
| Video file not found | Clean error message showing the path that was tried |
| Video cannot be opened by OpenCV | Exits with descriptive error before processing begins |

---

## HTML Report Contents

The generated `emotion_timeline.html` is fully self-contained (~230KB with Chart.js inlined):

| Section | Description |
|---------|-------------|
| **Header** | Video filename, duration, FPS, frame count, generation timestamp |
| **Stat cards** | Dominant emotion, micro-expression count, suppression score (color-coded: green/yellow/red), emotional range (color-coded: blue/green/orange) |
| **River chart** | 7-band stacked area chart (X = time in seconds, Y = probability 0–100%) with red dashed vertical lines at each micro-expression timestamp and emotion labels |
| **Time-in-state table** | Each emotion's dominance percentage with colored progress bars |
| **Distribution donut** | Overall emotion proportions across the full session |
| **Micro-expression events table** | Each event with #, timestamp, emotion badge, confidence %, duration, and context (neutral → emotion → neutral) |
| **Transitions table** | Sustained emotion shifts (held ≥ 0.5s) showing from → to emotions with timestamps |

**Works completely offline. Zero CDN links. Zero external script tags.**

---

## Output Schema

`emotion_timeline_output.json` matches the provided `emotion_timeline.json` schema exactly:

```json
{
  "source": "p6_emotion_timeline",
  "video": "video_sample_1.mov",
  "duration_sec": 22.72,
  "fps_analyzed": 8,
  "dominant_emotion": "neutral",
  "emotion_time_pct": {
    "angry": 6.3,
    "disgust": 0.0,
    "fear": 5.3,
    "happy": 5.8,
    "neutral": 67.4,
    "sad": 14.7,
    "surprise": 0.5
  },
  "suppression_score": 25,
  "emotional_range_score": 100,
  "micro_expressions": [
    {
      "type": "micro_expression",
      "emotion": "fear",
      "probability": 55.85,
      "timestamp_sec": 1.8,
      "duration_sec": 0.125,
      "preceding_emotion": "neutral",
      "following_emotion": "neutral"
    }
  ],
  "transitions": [],
  "frame_series": [
    { "t": 0.0, "emotions": { "angry": 0.0, "disgust": 0.0, ... } }
  ]
}
```

This JSON integrates directly as `person_profiles[pid]['emotion_timeline']` in the Sentio Mind report. No key names were modified from the provided schema.

---

## Deliverables

| # | File | Description |
|---|------|-------------|
| 1 | `solution.py` | Complete working analysis script — all functions from template implemented |
| 2 | `emotion_timeline.html` | Self-contained river chart report with statistics — works offline |
| 3 | `emotion_timeline_output.json` | Integration JSON matching `emotion_timeline.json` schema exactly |
| 4 | `demo.mp4` | Screen recording of full pipeline execution (< 2 min) |

---

## Project Files

```
sentio-poc-emotion-timeline/
├── solution.py                     ← Main analysis pipeline (all logic, single file)
├── emotion_timeline.html           ← Generated: river chart + stats report
├── emotion_timeline_output.json    ← Generated: integration JSON
├── demo.mp4                        ← Screen recording of working pipeline
├── download_chartjs.py             ← One-time Chart.js download helper
├── _chartjs_cached.js              ← Chart.js v4.4.0 source (for offline HTML)
├── requirements.txt                ← Pinned dependencies
├── README.md                       ← This file
└── .gitignore                      ← Keeps repo clean
```

---

## Tech Stack

| Library | Version | Role |
|---------|---------|------|
| OpenCV | 4.9.0 | Video I/O, face detection (Haar cascade), DNN backend for FER+ |
| DeepFace | 0.0.93 | Primary emotion classification engine |
| NumPy | 1.26.4 | Array operations, statistical computations (std, softmax) |
| Chart.js | 4.4.0 | Stacked area river chart visualization (bundled inline) |
| Python | 3.9–3.12 | Runtime (3.13 has dependency compatibility issues with DeepFace) |

---

*Sentio Mind · 2026*