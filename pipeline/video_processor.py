"""
pipeline/video_processor.py
Face-tracked 9:16 crop + karaoke-style SRT captions, all via FFmpeg.
MediaPipe is used only to sample face positions; the heavy lifting is FFmpeg.
"""

import os
import subprocess
import re
import numpy as np

try:
    import cv2
    import mediapipe as mp
    _HAS_MEDIAPIPE = True
except ImportError:
    _HAS_MEDIAPIPE = False


# ─────────────────────────────────────────────────────────────────────────────
# Face detection helpers
# ─────────────────────────────────────────────────────────────────────────────

def _get_video_info(video_path: str) -> dict:
    """Return width, height, fps of the video."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate",
            "-of", "default=noprint_wrappers=1",
            video_path,
        ],
        capture_output=True, text=True, check=True,
    )
    info = {}
    for line in result.stdout.splitlines():
        k, _, v = line.partition("=")
        info[k.strip()] = v.strip()

    width  = int(info.get("width",  1920))
    height = int(info.get("height", 1080))
    fps_raw = info.get("r_frame_rate", "30/1")
    num, _, den = fps_raw.partition("/")
    fps = float(num) / float(den) if den else float(num)
    return {"width": width, "height": height, "fps": fps}


def _sample_face_x(video_path: str, start: float, end: float, width: int, height: int) -> float:
    """
    Sample up to 8 frames and return the average horizontal face-centre (in pixels).
    Falls back to frame centre if MediaPipe is unavailable or no face is found.
    """
    if not _HAS_MEDIAPIPE:
        return width / 2.0

    cap = cv2.VideoCapture(video_path)
    sample_times = np.linspace(start, end, min(8, max(2, int(end - start) // 5)))
    face_xs = []

    mp_fd = mp.solutions.face_detection
    with mp_fd.FaceDetection(model_selection=1, min_detection_confidence=0.4) as detector:
        for t in sample_times:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = cap.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = detector.process(rgb)
            if res.detections:
                bb = res.detections[0].location_data.relative_bounding_box
                face_xs.append((bb.xmin + bb.width / 2) * width)

    cap.release()
    return float(np.mean(face_xs)) if face_xs else width / 2.0


def _compute_crop(face_x: float, vid_w: int, vid_h: int) -> dict:
    """
    Compute crop rectangle for 9:16 vertical output.
    Target: 1080 × 1920 (or scaled version preserving 9:16).
    """
    target_w = int(vid_h * 9 / 16)

    if target_w <= vid_w:
        # Standard case: crop horizontally
        cx = int(face_x - target_w / 2)
        cx = max(0, min(cx, vid_w - target_w))
        return {"x": cx, "y": 0, "w": target_w, "h": vid_h}
    else:
        # Video already narrower than 9:16 – letterbox / pad instead
        # Just crop vertically to correct aspect
        target_h = int(vid_w * 16 / 9)
        cy = max(0, (vid_h - target_h) // 2)
        return {"x": 0, "y": cy, "w": vid_w, "h": min(target_h, vid_h)}


# ─────────────────────────────────────────────────────────────────────────────
# SRT helpers
# ─────────────────────────────────────────────────────────────────────────────

def _fmt_srt_time(t: float) -> str:
    t = max(0.0, t)
    h  = int(t // 3600)
    m  = int((t % 3600) // 60)
    s  = int(t % 60)
    ms = int(round((t % 1) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _build_srt(words: list[dict], clip_start: float, clip_end: float) -> str:
    """
    Build karaoke-style SRT with chunks of ~4 words, timestamps offset so that
    t=0 is the start of the clip.
    """
    clip_words = [
        w for w in words
        if w["start"] >= clip_start - 0.05 and w["end"] <= clip_end + 0.05
    ]
    if not clip_words:
        return ""

    chunk_size = 4
    chunks = [clip_words[i : i + chunk_size] for i in range(0, len(clip_words), chunk_size)]

    lines = []
    for idx, chunk in enumerate(chunks, 1):
        t_in  = chunk[0]["start"] - clip_start
        t_out = chunk[-1]["end"]  - clip_start
        text  = " ".join(w["word"].strip() for w in chunk).upper()
        lines.append(
            f"{idx}\n{_fmt_srt_time(t_in)} --> {_fmt_srt_time(t_out)}\n{text}\n"
        )

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# FFmpeg helpers
# ─────────────────────────────────────────────────────────────────────────────

def _escape_ffmpeg_text(text: str) -> str:
    """Escape special characters for ffmpeg drawtext."""
    text = text.replace("\\", "\\\\")
    text = text.replace("'",  "\\'")
    text = text.replace(":",  "\\:")
    # Truncate if very long
    if len(text) > 60:
        text = text[:57] + "..."
    return text


def _build_ffmpeg_cmd(
    input_path: str,
    output_path: str,
    start: float,
    duration: float,
    crop: dict,
    srt_path: str,
    hook: str,
) -> list[str]:
    """
    Assemble the ffmpeg command:
      1. Trim the clip (-ss / -t)
      2. Crop → scale to 1080×1920
      3. Burn SRT captions (bottom, white bold text, black outline)
      4. Drawtext hook headline (top third, 3 s)
    """
    # Crop + scale to 1080×1920
    vf_parts = [
        f"crop={crop['w']}:{crop['h']}:{crop['x']}:{crop['y']}",
        "scale=1080:1920:flags=lanczos",
    ]

    # SRT captions
    srt_style = (
        "FontName=Arial,"
        "FontSize=26,"
        "Bold=1,"
        "PrimaryColour=&H00FFFFFF,"   # white
        "OutlineColour=&H00000000,"   # black outline
        "BorderStyle=3,"
        "Outline=2,"
        "Shadow=0,"
        "Alignment=2,"               # bottom-centre
        "MarginV=100"
    )
    # Use forward slashes – safer across platforms
    srt_safe = srt_path.replace("\\", "/")
    if os.path.exists(srt_path) and os.path.getsize(srt_path) > 0:
        vf_parts.append(f"subtitles='{srt_safe}':force_style='{srt_style}'")

    # Hook headline (top third, visible for first 3 s or full clip if short)
    show_hook_until = min(3.5, duration)
    hook_escaped = _escape_ffmpeg_text(hook)
    vf_parts.append(
        f"drawtext="
        f"text='{hook_escaped}':"
        f"fontcolor=white:"
        f"fontsize=42:"
        f"fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:"
        f"x=(w-text_w)/2:"
        f"y=h*0.08:"
        f"enable='between(t,0,{show_hook_until})':"
        f"box=1:"
        f"boxcolor=black@0.55:"
        f"boxborderw=14"
    )

    vf = ",".join(vf_parts)

    return [
        "ffmpeg", "-y",
        "-ss", str(start),
        "-i",  input_path,
        "-t",  str(duration),
        "-vf", vf,
        "-c:v", "libx264",
        "-crf", "22",
        "-preset", "fast",
        "-c:a", "aac",
        "-b:a", "128k",
        "-movflags", "+faststart",
        output_path,
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def process_clip(
    video_path: str,
    clip: dict,
    transcript: dict,
    output_path: str,
) -> None:
    """
    Full pipeline for a single clip:
      - Face detection → smart crop params
      - SRT generation from word timestamps
      - FFmpeg encode: 9:16, captions, hook headline
    """
    start    = float(clip["start_time"])
    end      = float(clip["end_time"])
    duration = end - start
    hook     = clip.get("hook", "")

    # ── 1. Video info ──────────────────────────────────────────────────────
    info = _get_video_info(video_path)
    vid_w, vid_h = info["width"], info["height"]

    # ── 2. Face detection ──────────────────────────────────────────────────
    face_x = _sample_face_x(video_path, start, end, vid_w, vid_h)
    crop   = _compute_crop(face_x, vid_w, vid_h)

    # ── 3. SRT ────────────────────────────────────────────────────────────
    srt_path = output_path.replace(".mp4", ".srt")
    srt_content = _build_srt(transcript.get("words", []), start, end)
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(srt_content)

    # ── 4. FFmpeg ─────────────────────────────────────────────────────────
    cmd = _build_ffmpeg_cmd(
        input_path=video_path,
        output_path=output_path,
        start=start,
        duration=duration,
        crop=crop,
        srt_path=srt_path,
        hook=hook,
    )
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg failed for clip '{hook}':\n"
            f"STDERR: {result.stderr[-2000:]}"
        )
