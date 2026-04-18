# 🎬 AttentionX – Automated Viral Clip Generator

> **UnsaidTalks × AttentionX AI Hackathon Submission**

Turn any long-form lecture, podcast, or mentorship session into a week's worth of scroll-stopping, vertical short-form clips — fully automated.

---

## 🎥 Demo Video

> 📹 **[Watch the demo here →](YOUR_GOOGLE_DRIVE_LINK_HERE)**  
> *(Replace with your screen-recording link before submitting)*

---

## ✨ What it does

| Step | What happens | Technology |
|------|-------------|------------|
| 1 | User uploads a long video (MP4/MOV/MKV) | Streamlit |
| 2 | Audio is extracted and transcribed with word-level timestamps | OpenAI Whisper |
| 3 | High-energy "passionate" moments are detected from audio waveforms | Librosa + SciPy |
| 4 | AI selects the N best viral clip windows and writes a hook headline for each | Google Gemini 1.5 Flash |
| 5 | The speaker's face is tracked across sampled frames | MediaPipe Face Detection |
| 6 | Each clip is trimmed, smart-cropped to 9:16, captioned karaoke-style, and overlaid with the hook | FFmpeg |
| 7 | Ready-to-post MP4 files are shown in-app and available for download | Streamlit |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- **ffmpeg** installed system-wide  
  - macOS: `brew install ffmpeg`  
  - Ubuntu/Debian: `sudo apt install ffmpeg`  
  - Windows: [Download from ffmpeg.org](https://ffmpeg.org/download.html) and add to PATH

### Installation

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/attentionx.git
cd attentionx

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure API keys
cp .env.example .env
# Edit .env with your OpenAI and Gemini keys
```

### Run

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 🔑 API Keys

| Key | Where to get it | Used for |
|-----|----------------|----------|
| `OPENAI_API_KEY` | [platform.openai.com](https://platform.openai.com) | Whisper transcription |
| `GEMINI_API_KEY` | [aistudio.google.com](https://aistudio.google.com) | Clip selection & hook generation |

Keys can also be entered directly in the app sidebar without editing `.env`.

---

## 🏗️ Project Structure

```
attentionx/
├── app.py                    # Streamlit UI and pipeline orchestration
├── pipeline/
│   ├── __init__.py
│   ├── transcribe.py         # OpenAI Whisper – word-level transcript
│   ├── peaks.py              # Librosa – audio energy peak detection
│   ├── analyze.py            # Gemini 1.5 Flash – clip selection + hooks
│   └── video_processor.py   # MediaPipe face tracking + FFmpeg encoding
├── outputs/                  # Generated clips saved here
├── requirements.txt
├── .env.example
└── README.md
```

---

## ⚙️ Configuration Options (sidebar)

| Option | Default | Description |
|--------|---------|-------------|
| Number of clips | 3 | How many viral clips to generate |
| Max clip duration | 60 s | Maximum length of each output clip |

---

## 🧠 Technical Deep-dive

### Emotional Peak Detection
Librosa computes frame-level **RMS energy** and **spectral flux**. A combined score (70% RMS + 30% flux) is peak-picked with `scipy.signal.find_peaks`, ensuring peaks are at least 10 seconds apart. This gives Gemini a list of genuinely passionate moments to anchor clip selection.

### Gemini Clip Selection
The full timestamped transcript is sent to **Gemini 1.5 Flash** with a carefully engineered prompt. Gemini returns structured JSON: `start_time`, `end_time`, a 5–9 word `hook`, a viral `reason`, and a `sentiment` label. Temperature is set to 0.4 for consistent but creative output.

### Smart Crop to 9:16
Up to 8 frames are sampled across the clip duration. **MediaPipe Face Detection** locates the speaker in each frame. The average horizontal face-centre is used to compute a crop rectangle that keeps the speaker in frame, then FFmpeg scales the result to **1080 × 1920**.

### Karaoke Captions
Whisper returns word-level timestamps. Words are grouped into 4-word chunks and written as an **SRT file**. FFmpeg's `subtitles` filter burns them in — white bold text with black outline at 26pt, positioned at the bottom of the frame.

### Hook Headline Overlay
The hook is rendered via FFmpeg's `drawtext` filter at the top of the frame for the first 3.5 seconds of each clip — styled like a TikTok title card.

---

## 📊 Evaluation Criteria Mapping

| Criterion | How we address it |
|-----------|------------------|
| **Impact (20%)** | End-to-end automation: one upload → multiple post-ready clips |
| **Innovation (20%)** | Combined audio energy + Gemini semantic analysis for clip selection |
| **Technical Execution (20%)** | Clean modular Python, error handling, ffmpeg-native encoding |
| **User Experience (25%)** | Streamlit UI with progress updates, previews, and one-click download |
| **Presentation (15%)** | See demo video link above |

---

## 🛠️ Known Limitations

- **Whisper API limit**: Audio > 25 MB is rejected. Keep input videos under ~90 min.
- **MediaPipe**: Works best with a single visible speaker. Group settings may result in centre-crop fallback.
- **Font path**: The hook drawtext uses DejaVu Sans Bold (standard on Linux). On macOS/Windows, FFmpeg will fall back to a default font automatically.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

*Built with ❤️ for the UnsaidTalks × AttentionX AI Hackathon.*
