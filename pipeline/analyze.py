import json
import re
from google import genai
from google.genai import types

_SYSTEM = """You are a viral short-form content strategist with 10 years experience
creating TikTok, Instagram Reels, and YouTube Shorts. You identify moments that
make people stop scrolling."""

def _build_prompt(segments, peaks, max_clips, clip_duration):
    seg_lines = "\n".join(
        f"[{s['start']:.1f}s -> {s['end']:.1f}s] {s['text'].strip()}"
        for s in segments
    )
    peak_lines = ", ".join(f"{p['time']:.1f}s" for p in peaks[:8])
    return f"""{_SYSTEM}

=== TRANSCRIPT (with timestamps) ===
{seg_lines}

=== HIGH-ENERGY AUDIO MOMENTS ===
{peak_lines}

=== YOUR TASK ===
Select the {max_clips} BEST moments to cut into viral short-form clips.
Each clip must be at most {clip_duration} seconds long.
Prioritise moments with surprising facts, bold claims, or profound insights.
Start with something that immediately grabs attention.

Return ONLY a valid JSON array with exactly {max_clips} objects, each with:
  "start_time": float, "end_time": float, "hook": string (5-9 words),
  "reason": string, "sentiment": string (inspiring|shocking|educational|emotional|funny)
"""

def analyze_transcript(transcript, peaks, api_key, max_clips=3, clip_duration=60):
    client = genai.Client(api_key=api_key)
    prompt = _build_prompt(transcript["segments"], peaks, max_clips, clip_duration)
    response = client.models.generate_content(
        model="gemini-1.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.4),
    )
    raw = response.text.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    clips = json.loads(raw)
    video_duration = transcript["segments"][-1]["end"] if transcript["segments"] else 9999
    validated = []
    for c in clips:
        start = max(0.0, float(c["start_time"]))
        end = min(float(c["end_time"]), video_duration)
        if end - start > clip_duration:
            end = start + clip_duration
        if end > start:
            c["start_time"] = start
            c["end_time"] = end
            validated.append(c)
    return validated[:max_clips]
