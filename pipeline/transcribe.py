"""
pipeline/transcribe.py
Transcribes video audio using OpenAI Whisper API with word-level timestamps.
"""

import os
import subprocess
from openai import OpenAI


def extract_audio(video_path: str, out_wav: str) -> None:
    """Extract mono 16kHz WAV from video via ffmpeg."""
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", video_path,
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            out_wav,
        ],
        check=True,
        capture_output=True,
    )


def transcribe_video(video_path: str, api_key: str) -> dict:
    """
    Returns:
        {
            "text": str,
            "segments": [{"start": float, "end": float, "text": str}, ...],
            "words":    [{"word": str, "start": float, "end": float}, ...],
        }
    """
    client = OpenAI(api_key=api_key)

    audio_path = video_path.replace(".mp4", "_whisper.wav")
    extract_audio(video_path, audio_path)

    # Whisper has a 25 MB limit – for long videos consider chunking.
    file_size_mb = os.path.getsize(audio_path) / (1024 * 1024)
    if file_size_mb > 24:
        raise ValueError(
            f"Audio is {file_size_mb:.1f} MB – Whisper API limit is 25 MB. "
            "Please trim the video or use a shorter clip."
        )

    with open(audio_path, "rb") as f:
        response = client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
            response_format="verbose_json",
            timestamp_granularities=["word", "segment"],
        )

    segments = [
        {"start": seg.start, "end": seg.end, "text": seg.text}
        for seg in (response.segments or [])
    ]
    words = [
        {"word": w.word, "start": w.start, "end": w.end}
        for w in (response.words or [])
    ]

    return {"text": response.text, "segments": segments, "words": words}
