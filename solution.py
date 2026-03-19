import os
import sys
import cv2
import json
import logging
import numpy as np
from pathlib import Path
from datetime import datetime

# ---------------------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("solution")

# ---------------------------------------------------------------------------
# CONFIG — values from template, do not change
# ---------------------------------------------------------------------------
VIDEO_PATH      = Path("video_sample_1.mov")
REPORT_HTML_OUT = Path("emotion_timeline.html")
OUTPUT_JSON     = Path("emotion_timeline_output.json")
MODELS_DIR      = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

ANALYSIS_FPS    = 8
MICRO_MAX_SEC   = 0.5
MICRO_MIN_PROB  = 40.0      # on 0-100 scale
NEUTRAL_MIN     = 50.0      # on 0-100 scale

EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

EMOTION_COLORS = {
    "happy":    "#22c55e",
    "neutral":  "#94a3b8",
    "sad":      "#3b82f6",
    "angry":    "#ef4444",
    "fear":     "#a855f7",
    "surprise": "#eab308",
    "disgust":  "#f97316",
}

# Pre-load Haar cascade once (avoid re-reading XML every frame)
_FACE_CASCADE = None

def _get_face_cascade():
    """Lazy-load and cache the Haar cascade classifier."""
    global _FACE_CASCADE
    if _FACE_CASCADE is None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _FACE_CASCADE = cv2.CascadeClassifier(cascade_path)
    return _FACE_CASCADE


# ---------------------------------------------------------------------------
# EMOTION MODEL LOADER
# ---------------------------------------------------------------------------
def load_emotion_model():
    """
    Try DeepFace first.
    If not installed, try loading models/emotion_ferplus.onnx with OpenCV DNN.
    If neither available, return (None, 'fallback').

    Returns:
        (model_object, model_type_string)
    """
    # Attempt 1: DeepFace
    try:
        from deepface import DeepFace
        logger.info("Emotion model loaded: DeepFace")
        return DeepFace, "deepface"
    except ImportError:
        logger.info("DeepFace not installed, trying FER+ ONNX fallback...")

    # Attempt 2: FER+ ONNX
    onnx_path = MODELS_DIR / "emotion_ferplus.onnx"
    if onnx_path.exists():
        net = cv2.dnn.readNetFromONNX(str(onnx_path))
        logger.info("Emotion model loaded: FER+ ONNX (%s)", onnx_path)
        return net, "ferplus"

    # Attempt 3: fallback
    logger.warning(
        "No emotion model found. Install deepface or place "
        "emotion_ferplus.onnx in models/. Using neutral fallback."
    )
    return None, "fallback"


# ---------------------------------------------------------------------------
# EMOTION ANALYSIS — ONE FACE CROP
# ---------------------------------------------------------------------------
def analyse_emotion(face_crop, model, model_type):
    """
    Analyse a single face crop and return emotion probabilities.

    Args:
        face_crop:   RGB numpy array of the cropped face region
        model:       model object from load_emotion_model()
        model_type:  one of "deepface", "ferplus", "fallback"

    Returns:
        dict mapping each of the 7 EMOTIONS to a probability (0-100 scale).
        Values sum to 100.
    """
    if model_type == "deepface":
        try:
            result = model.analyze(
                face_crop,
                actions=["emotion"],
                enforce_detection=False,
                silent=True,
            )
            if isinstance(result, list):
                result = result[0]
            raw = result.get("emotion", {})

            # Map DeepFace keys to our EMOTIONS list
            out = {}
            for emo in EMOTIONS:
                out[emo] = float(raw.get(emo, 0.0))

            # Normalize so values sum to exactly 100
            total = sum(out.values())
            if total > 0:
                out = {k: round(v / total * 100.0, 2) for k, v in out.items()}
            else:
                out = {e: 0.0 for e in EMOTIONS}
                out["neutral"] = 100.0
            return out

        except Exception as exc:
            logger.debug("DeepFace analyse failed on frame: %s", exc)
            # Fall through to fallback return

    elif model_type == "ferplus":
        # FER+ ONNX expects 48x48 grayscale input
        gray = cv2.cvtColor(face_crop, cv2.COLOR_RGB2GRAY)
        gray_resized = cv2.resize(gray, (48, 48))
        blob = cv2.dnn.blobFromImage(gray_resized, scalefactor=1.0, size=(48, 48))
        model.setInput(blob)
        preds = model.forward()[0]

        # ONNX output order (8 classes):
        #   neutral, happy, surprise, sad, angry, disgust, fear, contempt
        # Drop contempt (index 7), keep first 7
        fer_order = ["neutral", "happy", "surprise", "sad", "angry", "disgust", "fear"]
        preds = preds[:7].astype(float)

        # Softmax
        exp_preds = np.exp(preds - np.max(preds))
        probs = exp_preds / np.sum(exp_preds)

        out = {e: 0.0 for e in EMOTIONS}
        for idx, emo_name in enumerate(fer_order):
            out[emo_name] = round(float(probs[idx]) * 100.0, 2)
        return out

    # Fallback: neutral = 100
    return {e: (100.0 if e == "neutral" else 0.0) for e in EMOTIONS}


# ---------------------------------------------------------------------------
# FACE DETECTION — PRIMARY FACE IN FRAME
# ---------------------------------------------------------------------------
def detect_primary_face(frame):
    """
    Detect the largest face in a BGR frame.

    Args:
        frame: BGR numpy array (raw from cv2.VideoCapture)

    Returns:
        (face_crop_rgb, (x, y, w, h))  if face found
        (None, None)                    if no face detected
    """
    cascade = _get_face_cascade()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
    )

    if len(faces) == 0:
        return None, None

    # Pick the largest face by area
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])

    # Add padding, clamped to frame boundaries
    pad = 20
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(frame.shape[1], x + w + pad)
    y2 = min(frame.shape[0], y + h + pad)

    crop_bgr = frame[y1:y2, x1:x2]
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    return crop_rgb, (x, y, w, h)


# ---------------------------------------------------------------------------
# MICRO-EXPRESSION DETECTION
# ---------------------------------------------------------------------------
def detect_micro_expressions(frame_series):
    """
    Scan frame_series for micro-expression events.

    A micro-expression is defined as:
      1. A non-neutral emotion appears with probability > MICRO_MIN_PROB (40)
      2. It lasts < MICRO_MAX_SEC (0.5s)
      3. Preceded AND followed by neutral >= NEUTRAL_MIN (50)

    Args:
        frame_series: list of {"t": float, "emotions": dict}

    Returns:
        list of micro-expression event dicts
    """
    micro = []
    n = len(frame_series)
    i = 0

    while i < n:
        emos = frame_series[i]["emotions"]

        # Find strongest non-neutral emotion above threshold
        peak_emo = None
        peak_prob = 0.0
        for emo in EMOTIONS:
            if emo == "neutral":
                continue
            if emos.get(emo, 0) > MICRO_MIN_PROB and emos.get(emo, 0) > peak_prob:
                peak_emo = emo
                peak_prob = emos[emo]

        if peak_emo is None:
            i += 1
            continue

        # Check preceding frame is neutral
        if i == 0 or frame_series[i - 1]["emotions"].get("neutral", 0) < NEUTRAL_MIN:
            i += 1
            continue

        # Count consecutive frames where this emotion stays above threshold
        burst_start = i
        j = i
        while j < n and frame_series[j]["emotions"].get(peak_emo, 0) > MICRO_MIN_PROB:
            j += 1

        burst_end = j  # first frame AFTER the burst
        burst_frames = burst_end - burst_start

        # Calculate duration
        if burst_frames <= 1:
            duration = 1.0 / ANALYSIS_FPS
        else:
            duration = frame_series[burst_end - 1]["t"] - frame_series[burst_start]["t"]
            duration += 1.0 / ANALYSIS_FPS  # include last frame's duration

        # Check: burst is short enough AND followed by neutral
        if duration < MICRO_MAX_SEC and burst_end < n:
            if frame_series[burst_end]["emotions"].get("neutral", 0) >= NEUTRAL_MIN:
                micro.append({
                    "type":              "micro_expression",
                    "emotion":           peak_emo,
                    "probability":       round(peak_prob, 2),
                    "timestamp_sec":     round(frame_series[burst_start]["t"], 3),
                    "duration_sec":      round(duration, 3),
                    "preceding_emotion": "neutral",
                    "following_emotion": "neutral",
                })

        # Skip past the burst
        i = max(i + 1, burst_end)

    return micro


# ---------------------------------------------------------------------------
# EMOTION TRANSITIONS
# ---------------------------------------------------------------------------
def detect_transitions(frame_series):
    """
    Detect emotion transitions — when the dominant emotion changes and the
    new state holds for at least 0.5 seconds.

    Args:
        frame_series: list of {"t": float, "emotions": dict}

    Returns:
        list of transition dicts
    """
    transitions = []
    if not frame_series:
        return transitions

    def dominant(emos):
        return max(emos, key=emos.get)

    current_emo = dominant(frame_series[0]["emotions"])
    state_start = frame_series[0]["t"]
    n = len(frame_series)

    for i in range(1, n):
        t = frame_series[i]["t"]
        dom = dominant(frame_series[i]["emotions"])

        if dom != current_emo:
            # Check if the new emotion holds for >= 0.5s
            holds = True
            j = i
            while j < n and frame_series[j]["t"] - t < 0.5:
                if dominant(frame_series[j]["emotions"]) != dom:
                    holds = False
                    break
                j += 1

            if holds and (j > i):  # at least one confirmation frame
                transitions.append({
                    "from_emotion":  current_emo,
                    "to_emotion":    dom,
                    "timestamp_sec": round(t, 3),
                    "duration_sec":  round(t - state_start, 3),
                })
                current_emo = dom
                state_start = t

    return transitions


# ---------------------------------------------------------------------------
# SUPPRESSION & RANGE SCORES
# ---------------------------------------------------------------------------
def compute_suppression_score(frame_series, micro_expressions):
    """
    Suppression Score (0-100):
        (micro_expression_count / total_expression_events) * 100
        where total_expression_events = frames with any non-neutral emotion > 35

    Returns:
        int 0-100
    """
    total_expression_events = 0
    for f in frame_series:
        if any(v > 35.0 for k, v in f["emotions"].items() if k != "neutral"):
            total_expression_events += 1

    if total_expression_events == 0:
        return 0

    score = (len(micro_expressions) / total_expression_events) * 100.0
    return int(min(100, round(score)))


def compute_emotional_range(frame_series):
    """
    Emotional Range Score (0-100):
        distinct = emotions that appeared with prob > 30 at least once
        range_score = min(100, (distinct / 7) * 100 + std(all_probs) * 2)

    Returns:
        int 0-100
    """
    if not frame_series:
        return 0

    # Count distinct emotions (all 7, including neutral) with prob > 30
    seen = set()
    for f in frame_series:
        for emo, prob in f["emotions"].items():
            if prob > 30.0:
                seen.add(emo)
    distinct = len(seen)

    # Std of ALL probability values across ALL frames
    all_probs = []
    for f in frame_series:
        all_probs.extend(f["emotions"].values())
    std_val = float(np.std(all_probs)) if all_probs else 0.0

    score = (distinct / 7.0) * 100.0 + std_val * 2.0
    return int(min(100, round(score)))


# ---------------------------------------------------------------------------
# HTML RIVER CHART — fully self-contained, no CDN
# ---------------------------------------------------------------------------
def _load_chartjs_source():
    """
    Load Chart.js source for inline embedding.
    Checks local cache first, then attempts download, then fails with instructions.
    """
    cache_path = Path("_chartjs_cached.js")

    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8")

    # Attempt download
    try:
        import urllib.request
        url = "https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"
        logger.info("Downloading Chart.js from %s ...", url)
        urllib.request.urlretrieve(url, str(cache_path))
        return cache_path.read_text(encoding="utf-8")
    except Exception as exc:
        logger.warning("Could not download Chart.js: %s", exc)

    # Final fallback: exit with clear instructions
    sys.exit(
        "\n[ERROR] Chart.js is required for the HTML report.\n"
        "Download it manually and place in project root:\n\n"
        "  curl -o _chartjs_cached.js "
        "https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js\n"
    )


def generate_emotion_timeline_html(frame_series, micro_expressions,
                                   transitions, stats, output_path):
    """
    Generate a fully self-contained HTML report with:
      1. Stacked area river chart (Chart.js bundled inline)
      2. Vertical dashed lines at micro-expression events
      3. Stat summary cards
      4. Time-in-state table
      5. Micro-expression events table
      6. Transitions table
      7. Emotion distribution donut chart

    No external CDN dependencies — works completely offline.
    """
    chart_js_src = _load_chartjs_source()

    # Prepare chart data
    timestamps = [round(f["t"], 2) for f in frame_series]
    datasets_json = json.dumps([
        {
            "label": emo.capitalize(),
            "data": [round(f["emotions"].get(emo, 0), 2) for f in frame_series],
            "backgroundColor": EMOTION_COLORS[emo] + "cc",  # with alpha
            "borderColor": EMOTION_COLORS[emo],
            "borderWidth": 0.5,
            "fill": True,
            "pointRadius": 0,
            "tension": 0.4,
        }
        for emo in EMOTIONS
    ])

    # Micro-expression timestamps for vertical lines
    micro_timestamps = json.dumps([m["timestamp_sec"] for m in micro_expressions])
    micro_labels = json.dumps([m["emotion"].capitalize() for m in micro_expressions])

    # Distribution data for donut chart
    dist_data = json.dumps([round(stats["emotion_time_pct"].get(e, 0), 1) for e in EMOTIONS])
    dist_colors = json.dumps([EMOTION_COLORS[e] for e in EMOTIONS])
    dist_labels = json.dumps([e.capitalize() for e in EMOTIONS])

    # Suppression color coding
    sup_score = stats["suppression_score"]
    sup_color = "#22c55e" if sup_score < 40 else ("#eab308" if sup_score < 70 else "#ef4444")
    sup_label = "Low" if sup_score < 40 else ("Moderate" if sup_score < 70 else "High")

    # Range color coding
    rng_score = stats["emotional_range_score"]
    rng_color = "#3b82f6" if rng_score < 30 else ("#22c55e" if rng_score < 60 else "#f97316")
    rng_label = "Narrow" if rng_score < 30 else ("Moderate" if rng_score < 60 else "Wide")

    # Time-in-state rows
    time_rows = ""
    sorted_emos = sorted(stats["emotion_time_pct"].items(), key=lambda x: x[1], reverse=True)
    for emo, pct in sorted_emos:
        color = EMOTION_COLORS.get(emo, "#666")
        time_rows += (
            f'<tr>'
            f'<td><span class="emo-dot" style="background:{color}"></span>{emo.capitalize()}</td>'
            f'<td>{pct}%</td>'
            f'<td><div class="bar-bg"><div class="bar-fill" style="width:{pct}%;background:{color}"></div></div></td>'
            f'</tr>'
        )

    # Micro-expression rows
    micro_rows = ""
    if micro_expressions:
        for idx, m in enumerate(micro_expressions, 1):
            color = EMOTION_COLORS.get(m["emotion"], "#666")
            micro_rows += (
                f'<tr>'
                f'<td>{idx}</td>'
                f'<td>{m["timestamp_sec"]}s</td>'
                f'<td><span class="emo-badge" style="background:{color}20;color:{color};'
                f'border:1px solid {color}40">{m["emotion"].capitalize()}</span></td>'
                f'<td>{m["probability"]}%</td>'
                f'<td>{m["duration_sec"]}s</td>'
                f'<td class="context">neutral → {m["emotion"]} → neutral</td>'
                f'</tr>'
            )
    else:
        micro_rows = (
            '<tr><td colspan="6" class="empty-msg">'
            'No micro-expressions detected in this session</td></tr>'
        )

    # Transition rows
    trans_rows = ""
    if transitions:
        for idx, t in enumerate(transitions, 1):
            from_c = EMOTION_COLORS.get(t["from_emotion"], "#666")
            to_c = EMOTION_COLORS.get(t["to_emotion"], "#666")
            trans_rows += (
                f'<tr>'
                f'<td>{idx}</td>'
                f'<td>{t["timestamp_sec"]}s</td>'
                f'<td><span class="emo-badge" style="background:{from_c}20;color:{from_c};'
                f'border:1px solid {from_c}40">{t["from_emotion"].capitalize()}</span></td>'
                f'<td class="arrow-cell">→</td>'
                f'<td><span class="emo-badge" style="background:{to_c}20;color:{to_c};'
                f'border:1px solid {to_c}40">{t["to_emotion"].capitalize()}</span></td>'
                f'<td>{t["duration_sec"]}s</td>'
                f'</tr>'
            )
    else:
        trans_rows = (
            '<tr><td colspan="6" class="empty-msg">'
            'No sustained transitions detected</td></tr>'
        )

    gen_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SentioMind — Emotion Timeline</title>
<style>
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    background: #f0f2f5; color: #1a1a2e; line-height: 1.5;
  }}
  .header {{
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    color: white; padding: 28px 32px; margin-bottom: 24px;
  }}
  .header h1 {{
    font-size: 22px; font-weight: 600; letter-spacing: -0.3px;
    display: flex; align-items: center; gap: 10px;
  }}
  .header h1 .badge {{
    font-size: 11px; background: #22c55e; color: white; padding: 3px 10px;
    border-radius: 20px; font-weight: 500; letter-spacing: 0.5px; text-transform: uppercase;
  }}
  .header .meta {{
    margin-top: 8px; font-size: 13px; color: #94a3b8;
    display: flex; gap: 16px; flex-wrap: wrap;
  }}
  .header .meta span {{ display: flex; align-items: center; gap: 4px; }}
  .container {{ max-width: 1200px; margin: 0 auto; padding: 0 24px 40px; }}

  /* Stat Cards */
  .stats {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 24px; }}
  .stat-card {{
    background: white; border-radius: 12px; padding: 20px 24px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06), 0 1px 2px rgba(0,0,0,0.04);
  }}
  .stat-card .label {{
    font-size: 11px; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.8px; color: #64748b; margin-bottom: 8px;
  }}
  .stat-card .value {{ font-size: 28px; font-weight: 700; }}
  .stat-card .sub {{ font-size: 12px; color: #94a3b8; margin-top: 4px; }}

  /* Chart Section */
  .section {{
    background: white; border-radius: 12px; padding: 24px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06), 0 1px 2px rgba(0,0,0,0.04);
    margin-bottom: 24px;
  }}
  .section h2 {{
    font-size: 16px; font-weight: 600; margin-bottom: 4px; color: #0f172a;
  }}
  .section .desc {{
    font-size: 13px; color: #94a3b8; margin-bottom: 16px;
  }}
  .chart-wrap {{ position: relative; height: 320px; }}

  /* Tables */
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th {{
    text-align: left; padding: 10px 14px; font-weight: 600; font-size: 11px;
    text-transform: uppercase; letter-spacing: 0.6px; color: #64748b;
    border-bottom: 2px solid #e2e8f0; background: #f8fafc;
  }}
  td {{ padding: 10px 14px; border-bottom: 1px solid #f1f5f9; vertical-align: middle; }}
  tr:hover td {{ background: #f8fafc; }}
  .context {{ color: #94a3b8; font-style: italic; }}
  .arrow-cell {{ text-align: center; font-weight: 600; color: #94a3b8; padding: 10px 8px; }}
  .empty-msg {{ text-align: center; color: #94a3b8; padding: 24px 14px; font-style: italic; }}

  /* Emotion UI elements */
  .emo-dot {{
    display: inline-block; width: 10px; height: 10px; border-radius: 50%;
    margin-right: 8px; vertical-align: middle;
  }}
  .emo-badge {{
    display: inline-block; padding: 3px 10px; border-radius: 20px;
    font-size: 12px; font-weight: 500;
  }}

  /* Bar in time-in-state */
  .bar-bg {{
    height: 8px; background: #f1f5f9; border-radius: 4px; overflow: hidden;
    min-width: 100px;
  }}
  .bar-fill {{ height: 100%; border-radius: 4px; transition: width 0.3s; }}

  /* Grid layouts */
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px; margin-bottom: 24px; }}
  .grid-3-1 {{ display: grid; grid-template-columns: 2fr 1fr; gap: 24px; margin-bottom: 24px; }}

  /* Donut container */
  .donut-wrap {{ position: relative; height: 260px; display: flex; justify-content: center; }}

  /* Footer */
  .footer {{
    text-align: center; padding: 24px; color: #94a3b8; font-size: 12px;
    border-top: 1px solid #e2e8f0; margin-top: 16px;
  }}

  /* Responsive */
  @media (max-width: 768px) {{
    .stats {{ grid-template-columns: repeat(2, 1fr); }}
    .grid-2, .grid-3-1 {{ grid-template-columns: 1fr; }}
  }}
</style>
<script>
{chart_js_src}
</script>
</head>
<body>

<div class="header">
  <h1>SentioMind <span class="badge">Emotion Timeline</span></h1>
  <div class="meta">
    <span>📁 {stats["video"]}</span>
    <span>⏱ {stats["duration_sec"]}s duration</span>
    <span>🎯 {stats["fps_analyzed"]} fps analysed</span>
    <span>📊 {len(frame_series)} frames</span>
    <span>🕐 {gen_time}</span>
  </div>
</div>

<div class="container">

  <!-- Stat Cards -->
  <div class="stats">
    <div class="stat-card">
      <div class="label">Dominant Emotion</div>
      <div class="value" style="color:{EMOTION_COLORS.get(stats['dominant_emotion'], '#333')}">
        {stats["dominant_emotion"].capitalize()}
      </div>
      <div class="sub">{stats["emotion_time_pct"].get(stats["dominant_emotion"], 0)}% of session</div>
    </div>
    <div class="stat-card">
      <div class="label">Micro-Expressions</div>
      <div class="value">{len(micro_expressions)}</div>
      <div class="sub">sub-0.5s emotion flashes</div>
    </div>
    <div class="stat-card">
      <div class="label">Suppression Score</div>
      <div class="value" style="color:{sup_color}">{sup_score}</div>
      <div class="sub" style="color:{sup_color}">{sup_label} suppression</div>
    </div>
    <div class="stat-card">
      <div class="label">Emotional Range</div>
      <div class="value" style="color:{rng_color}">{rng_score}</div>
      <div class="sub" style="color:{rng_color}">{rng_label} range</div>
    </div>
  </div>

  <!-- River Chart -->
  <div class="section">
    <h2>Emotion River Chart</h2>
    <div class="desc">Stacked probability bands over time — dashed red lines mark micro-expression events</div>
    <div class="chart-wrap">
      <canvas id="riverChart"></canvas>
    </div>
  </div>

  <!-- Time-in-State + Donut -->
  <div class="grid-3-1">
    <div class="section">
      <h2>Time in State</h2>
      <div class="desc">Percentage of session each emotion was dominant</div>
      <table>
        <thead><tr><th>Emotion</th><th>%</th><th>Distribution</th></tr></thead>
        <tbody>{time_rows}</tbody>
      </table>
    </div>
    <div class="section">
      <h2>Distribution</h2>
      <div class="desc">Overall emotion breakdown</div>
      <div class="donut-wrap"><canvas id="donutChart"></canvas></div>
    </div>
  </div>

  <!-- Micro-Expressions Table -->
  <div class="section">
    <h2>Micro-Expression Events</h2>
    <div class="desc">Sub-second emotion flashes preceded and followed by neutral state</div>
    <table>
      <thead><tr><th>#</th><th>Time</th><th>Emotion</th><th>Confidence</th><th>Duration</th><th>Context</th></tr></thead>
      <tbody>{micro_rows}</tbody>
    </table>
  </div>

  <!-- Transitions Table -->
  <div class="section">
    <h2>Emotion Transitions</h2>
    <div class="desc">Sustained shifts in dominant emotion (held for ≥ 0.5s)</div>
    <table>
      <thead><tr><th>#</th><th>Time</th><th>From</th><th></th><th>To</th><th>Duration Held</th></tr></thead>
      <tbody>{trans_rows}</tbody>
    </table>
  </div>

  <div class="footer">
    Generated by SentioMind Emotion Timeline Analyzer — {gen_time}
  </div>
</div>

<script>
// ── River Chart (Stacked Area) ──
const microTimestamps = {micro_timestamps};
const microLabels = {micro_labels};

// Custom plugin: vertical dashed lines at micro-expression events
const microLinePlugin = {{
  id: 'microLines',
  afterDraw(chart) {{
    const ctx = chart.ctx;
    const xScale = chart.scales.x;
    const yScale = chart.scales.y;
    microTimestamps.forEach((ts, idx) => {{
      const xPos = xScale.getPixelForValue(ts);
      if (xPos === undefined) return;
      ctx.save();
      ctx.beginPath();
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = '#ef4444';
      ctx.lineWidth = 1.5;
      ctx.moveTo(xPos, yScale.top);
      ctx.lineTo(xPos, yScale.bottom);
      ctx.stroke();
      // Label
      ctx.setLineDash([]);
      ctx.fillStyle = '#ef4444';
      ctx.font = '10px sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(microLabels[idx] || '', xPos, yScale.top - 6);
      ctx.restore();
    }});
  }}
}};

new Chart(document.getElementById('riverChart'), {{
  type: 'line',
  data: {{
    labels: {json.dumps(timestamps)},
    datasets: {datasets_json}
  }},
  options: {{
    responsive: true,
    maintainAspectRatio: false,
    interaction: {{ mode: 'index', intersect: false }},
    plugins: {{
      tooltip: {{
        callbacks: {{
          title: (items) => 't = ' + items[0].label + 's',
          label: (item) => item.dataset.label + ': ' + item.raw.toFixed(1) + '%'
        }}
      }},
      legend: {{
        position: 'top',
        labels: {{ usePointStyle: true, pointStyle: 'circle', padding: 16, font: {{ size: 11 }} }}
      }}
    }},
    scales: {{
      x: {{
        title: {{ display: true, text: 'Time (seconds)', font: {{ size: 12 }} }},
        ticks: {{ maxTicksLimit: 20, font: {{ size: 10 }} }}
      }},
      y: {{
        stacked: true,
        min: 0,
        max: 100,
        title: {{ display: true, text: 'Probability (%)', font: {{ size: 12 }} }},
        ticks: {{ font: {{ size: 10 }} }}
      }}
    }}
  }},
  plugins: [microLinePlugin]
}});

// ── Donut Chart ──
new Chart(document.getElementById('donutChart'), {{
  type: 'doughnut',
  data: {{
    labels: {dist_labels},
    datasets: [{{
      data: {dist_data},
      backgroundColor: {dist_colors},
      borderWidth: 2,
      borderColor: '#ffffff'
    }}]
  }},
  options: {{
    responsive: true,
    maintainAspectRatio: false,
    plugins: {{
      legend: {{
        position: 'bottom',
        labels: {{ usePointStyle: true, pointStyle: 'circle', padding: 12, font: {{ size: 11 }} }}
      }}
    }}
  }}
}});
</script>

</body>
</html>"""

    output_path = Path(output_path)
    output_path.write_text(html, encoding="utf-8")
    logger.info("HTML report generated (%d chars) → %s", len(html), output_path)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
if __name__ == "__main__":

    # Accept optional CLI video path
    if len(sys.argv) > 1:
        VIDEO_PATH = Path(sys.argv[1])

    logger.info("=" * 56)
    logger.info("  SentioMind — Micro-Expression Timeline Analyzer")
    logger.info("=" * 56)
    logger.info("Video: %s", VIDEO_PATH)

    if not VIDEO_PATH.exists():
        sys.exit(f"[ERROR] Video not found: {VIDEO_PATH}")

    # ── Step 1: Load emotion model ──
    model, model_type = load_emotion_model()
    print(f"Emotion model: {model_type}")

    # ── Step 2: Open video ──
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open video: {VIDEO_PATH}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = total / fps_in
    sample_every = max(1, int(fps_in / ANALYSIS_FPS))

    logger.info("Native FPS: %.1f | Duration: %.1fs | Sampling every %d frames → ~%d fps",
                fps_in, dur, sample_every, ANALYSIS_FPS)

    # ── Step 3: Process frames ──
    frame_series = []
    frame_idx = 0
    faces_found = 0
    faces_missed = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % sample_every == 0:
            ts = frame_idx / fps_in
            face_crop, bbox = detect_primary_face(frame)

            if face_crop is not None:
                emotions = analyse_emotion(face_crop, model, model_type)
                faces_found += 1
            elif frame_series:
                # Interpolate: copy last known frame's emotions
                emotions = frame_series[-1]["emotions"].copy()
                faces_missed += 1
            else:
                # Very first frame, no face → default neutral
                emotions = {e: (100.0 if e == "neutral" else 0.0) for e in EMOTIONS}
                faces_missed += 1

            frame_series.append({"t": round(ts, 3), "emotions": emotions})

        frame_idx += 1

    cap.release()
    logger.info("Analysed %d frames over %.1fs (faces: %d found, %d interpolated)",
                len(frame_series), dur, faces_found, faces_missed)

    # ── Step 4: Detect micro-expressions & transitions ──
    micro_expressions = detect_micro_expressions(frame_series)
    logger.info("Micro-expressions detected: %d", len(micro_expressions))

    transitions = detect_transitions(frame_series)
    logger.info("Transitions detected: %d", len(transitions))

    # ── Step 5: Compute scores ──
    suppression = compute_suppression_score(frame_series, micro_expressions)
    emo_range = compute_emotional_range(frame_series)
    logger.info("Suppression score: %d | Emotional range: %d", suppression, emo_range)

    # ── Step 6: Calculate time-in-state ──
    emo_counts = {e: 0 for e in EMOTIONS}
    for fs in frame_series:
        dom = max(fs["emotions"], key=fs["emotions"].get)
        emo_counts[dom] += 1
    n = len(frame_series) or 1
    emo_time_pct = {e: round(c / n * 100, 1) for e, c in emo_counts.items()}
    dominant = max(emo_time_pct, key=emo_time_pct.get)

    # ── Step 7: Build stats & save JSON ──
    stats = {
        "source":                "p6_emotion_timeline",
        "video":                 str(VIDEO_PATH),
        "duration_sec":          round(dur, 2),
        "fps_analyzed":          ANALYSIS_FPS,
        "dominant_emotion":      dominant,
        "emotion_time_pct":      emo_time_pct,
        "suppression_score":     suppression,
        "emotional_range_score": emo_range,
        "micro_expressions":     micro_expressions,
        "transitions":           transitions,
        "frame_series":          frame_series,
    }

    with open(OUTPUT_JSON, "w") as f:
        json.dump(stats, f, indent=2)
    logger.info("JSON saved → %s", OUTPUT_JSON)

    # ── Step 8: Generate HTML report ──
    generate_emotion_timeline_html(
        frame_series, micro_expressions, transitions, stats, REPORT_HTML_OUT
    )

    # ── Summary ──
    print()
    print("=" * 50)
    print(f"  Dominant emotion : {dominant} ({emo_time_pct[dominant]}%)")
    print(f"  Micro-expressions: {len(micro_expressions)}")
    print(f"  Suppression score: {suppression}")
    print(f"  Emotional range  : {emo_range}")
    print(f"  Transitions      : {len(transitions)}")
    print(f"  Report → {REPORT_HTML_OUT}")
    print(f"  JSON   → {OUTPUT_JSON}")
    print("=" * 50)
