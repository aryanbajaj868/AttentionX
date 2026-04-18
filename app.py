import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import streamlit as st
import os
import tempfile
import shutil
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from pipeline.transcribe import transcribe_video
from pipeline.peaks import find_energy_peaks
from pipeline.analyze import analyze_transcript
from pipeline.video_processor import process_clip

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AttentionX – Viral Clip Generator",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title   { font-size:2.8rem; font-weight:800; color:#FF4B4B; }
    .sub-title    { font-size:1.1rem; color:#888; margin-bottom:1.5rem; }
    .clip-hook    { background:#FF4B4B22; border-left:4px solid #FF4B4B;
                    padding:0.5rem 1rem; border-radius:4px; font-weight:700;
                    font-size:1.05rem; margin-bottom:0.5rem; }
    .badge        { display:inline-block; padding:2px 8px; border-radius:12px;
                    font-size:0.75rem; font-weight:600; margin-right:4px; }
    .badge-inspire { background:#d4edda; color:#155724; }
    .badge-shock   { background:#f8d7da; color:#721c24; }
    .badge-edu     { background:#cce5ff; color:#004085; }
    .badge-emote   { background:#fff3cd; color:#856404; }
    .badge-funny   { background:#e2d9f3; color:#432874; }
    .step-box      { background:#1e1e2e; border-radius:8px; padding:1rem;
                     margin:0.5rem 0; border:1px solid #333; }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">🎬 AttentionX</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-title">Upload a long-form video → get viral 60-second vertical clips, '
    'auto-captioned & smart-cropped. Powered by Whisper + Gemini.</p>',
    unsafe_allow_html=True,
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")

    openai_key = st.text_input(
        "OpenAI API Key",
        type="password",
        value=os.getenv("OPENAI_API_KEY", ""),
        help="Used for Whisper transcription",
    )
    gemini_key = st.text_input(
        "Gemini API Key",
        type="password",
        value=os.getenv("GEMINI_API_KEY", ""),
        help="Used for clip selection & hook generation",
    )

    st.divider()
    st.subheader("🎛️ Clip Settings")
    max_clips = st.slider("Number of clips", 1, 5, 3)
    clip_duration = st.slider("Max clip duration (s)", 20, 90, 60)

    st.divider()
    st.subheader("ℹ️ How it works")
    st.markdown("""
1. **Whisper** transcribes audio with word timestamps  
2. **Librosa** detects high-energy audio peaks  
3. **Gemini** picks the best viral moments  
4. **MediaPipe** tracks the speaker's face  
5. **FFmpeg** crops to 9:16, burns captions  
    """)

# ── Upload ────────────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Drop your video here (MP4 / MOV / MKV)",
    type=["mp4", "mov", "mkv", "avi"],
)

if uploaded:
    st.video(uploaded)

# ── Run button ────────────────────────────────────────────────────────────────
can_run = bool(uploaded and openai_key and gemini_key)
if not can_run and uploaded:
    st.warning("Add your OpenAI and Gemini API keys in the sidebar to continue.")

if can_run and st.button("🚀 Generate Viral Clips", type="primary", use_container_width=True):

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        # Save upload
        input_path = os.path.join(tmpdir, "input.mp4")
        with open(input_path, "wb") as f:
            f.write(uploaded.getvalue())

        progress = st.progress(0)
        status   = st.empty()

        try:
            # ── Step 1: Transcribe ─────────────────────────────────────────
            status.info("🎙️ Step 1/4 — Transcribing with Whisper…")
            progress.progress(10)
            transcript = transcribe_video(input_path, openai_key)
            st.success(f"✅ Transcribed {len(transcript['segments'])} segments, "
                       f"{len(transcript['words'])} words.")

            # ── Step 2: Energy peaks ───────────────────────────────────────
            status.info("🔊 Step 2/4 — Detecting audio energy peaks…")
            progress.progress(28)
            peaks = find_energy_peaks(input_path)
            st.success(f"✅ Found {len(peaks)} high-energy moments.")

            # ── Step 3: Gemini clip selection ──────────────────────────────
            status.info("🤖 Step 3/4 — Gemini is picking the best moments…")
            progress.progress(45)
            clips = analyze_transcript(transcript, peaks, gemini_key, max_clips, clip_duration)
            st.success(f"✅ Gemini selected {len(clips)} viral clips.")

            # ── Step 4: Video processing ───────────────────────────────────
            results = []
            for i, clip in enumerate(clips):
                status.info(
                    f"🎬 Step 4/4 — Processing clip {i+1}/{len(clips)}: "
                    f'"{clip.get("hook","")}"…'
                )
                progress.progress(55 + i * (40 // len(clips)))

                tmp_out  = os.path.join(tmpdir, f"clip_{i+1}.mp4")
                final_out = output_dir / f"attentionx_clip_{i+1}.mp4"

                process_clip(input_path, clip, transcript, tmp_out)
                shutil.copy(tmp_out, final_out)

                with open(final_out, "rb") as f:
                    video_bytes = f.read()
                results.append((clip, video_bytes, str(final_out)))

            progress.progress(100)
            status.success("🎉 All clips ready!")

        except Exception as e:
            status.error(f"❌ Pipeline error: {e}")
            st.exception(e)
            st.stop()

    # ── Display results ───────────────────────────────────────────────────────
    st.divider()
    st.header(f"🎯 Your {len(results)} Viral Clips")

    badge_map = {
        "inspiring":    ("badge-inspire", "✨ Inspiring"),
        "shocking":     ("badge-shock",   "😱 Shocking"),
        "educational":  ("badge-edu",     "📚 Educational"),
        "emotional":    ("badge-emote",   "💫 Emotional"),
        "funny":        ("badge-funny",   "😂 Funny"),
    }

    cols = st.columns(len(results))
    for i, (clip, video_bytes, path) in enumerate(results):
        with cols[i]:
            sentiment = clip.get("sentiment", "inspiring").lower()
            bclass, blabel = badge_map.get(sentiment, ("badge-inspire", "✨"))
            duration = clip["end_time"] - clip["start_time"]

            st.markdown(
                f'<span class="badge {bclass}">{blabel}</span> '
                f'<span class="badge" style="background:#333;color:#ccc;">⏱ {duration:.0f}s</span>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="clip-hook">🎯 {clip.get("hook","")}</div>',
                unsafe_allow_html=True,
            )
            st.caption(
                f"📍 {clip['start_time']:.1f}s → {clip['end_time']:.1f}s  |  "
                f"💡 {clip.get('reason','')}"
            )
            st.video(video_bytes)
            st.download_button(
                label=f"⬇️ Download Clip {i+1}",
                data=video_bytes,
                file_name=f"attentionx_clip_{i+1}.mp4",
                mime="video/mp4",
                use_container_width=True,
            )

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption("AttentionX · Built for the UnsaidTalks × AttentionX AI Hackathon · Powered by Whisper, Gemini & MediaPipe")
