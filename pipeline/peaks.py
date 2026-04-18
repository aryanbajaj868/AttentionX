"""
pipeline/peaks.py
Uses Librosa to detect high-energy (passionate) moments in the audio.
"""

import subprocess
import numpy as np
import librosa
from scipy.signal import find_peaks


def _extract_audio_for_analysis(video_path: str) -> tuple:
    """Extract audio at 22050 Hz for librosa."""
    wav_path = video_path.replace(".mp4", "_librosa.wav")
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", video_path,
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "22050",
            "-ac", "1",
            wav_path,
        ],
        check=True,
        capture_output=True,
    )
    y, sr = librosa.load(wav_path, sr=22050)
    return y, sr


def find_energy_peaks(video_path: str, n_peaks: int = 10) -> list[dict]:
    """
    Returns a list of up to n_peaks dicts:
        {"time": float (seconds), "energy": float, "score": float}
    sorted by energy descending.
    """
    y, sr = _extract_audio_for_analysis(video_path)

    hop_length = 512
    frame_length = 2048

    # RMS energy
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)

    # Smooth with a 1-second window
    window = max(1, int(sr / hop_length))
    smoothed = np.convolve(rms, np.ones(window) / window, mode="same")

    # Spectral flux (sudden change → emotional moment)
    stft = np.abs(librosa.stft(y, n_fft=frame_length, hop_length=hop_length))
    flux = np.sum(np.diff(stft, axis=1) ** 2, axis=0)
    flux = np.pad(flux, (0, len(smoothed) - len(flux)), mode="constant")
    flux_norm = flux / (flux.max() + 1e-9)

    # Combined score: 70% RMS + 30% spectral flux
    rms_norm = smoothed / (smoothed.max() + 1e-9)
    score = 0.7 * rms_norm + 0.3 * flux_norm

    # Find peaks (min 10 s apart)
    min_dist = int(10 * sr / hop_length)
    peak_idxs, _ = find_peaks(score, distance=min_dist, prominence=0.05)

    if len(peak_idxs) == 0:
        # Fallback: return equally spaced high points
        top_idxs = np.argsort(score)[::-1][:n_peaks]
        peak_idxs = top_idxs

    # Sort by score, take top n
    peak_idxs = sorted(peak_idxs, key=lambda i: score[i], reverse=True)[:n_peaks]

    return [
        {
            "time":   float(times[i]),
            "energy": float(smoothed[i]),
            "score":  float(score[i]),
        }
        for i in peak_idxs
    ]
