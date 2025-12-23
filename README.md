# Voice Dataset Refinery

An automation tool to create high-quality datasets for AI voice cloning (e.g., Coqui TTS, Tortoise) from video or audio files.

## Features
- **Vocal Isolation:** Uses MDX-Net (via `audio-separator`) to extract clean vocals.
- **Voice Activity Detection (VAD):** Uses Silero VAD to identify speech and remove silence or background noise.
- **Auto-Segmentation:** Automatically splits audio into training-ready segments (2-12 seconds).
- **Normalization:** Normalizes all segments to -20 dBFS for consistent training.
- **Dataset Limit:** Automatically stops once it reaches a target duration (default: 5 minutes).

## Requirements
- Python 3.10+
- FFmpeg
- NVIDIA GPU (recommended for speed)

## Installation

1. Clone the repository.
2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/macOS
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   pip install torchcodec onnxruntime-gpu # Required for GPU acceleration and VAD
   ```

## Setup
Place your MDX-Net model file and configuration in the root directory:
- `model_vocals_mdx23c_sdr_10.17.ckpt`
- `config_vocals_mdx23c.yaml`

## Usage

Run the script providing an input video or audio file:

```bash
python refinery.py input_file.mp4
```

The script will:
1. Preprocess the file to 24kHz Mono WAV.
2. Isolate the vocals using the MDX-Net model.
3. Run VAD to find valid speech segments.
4. Export normalized 16-bit WAV segments to `output_dataset/wavs/`.
5. Generate a `compiled_5min_sample.wav` in the output folder.

## Constraints & Defaults
- **Sample Rate:** 24,000Hz (Optimized for voice cloning).
- **Segment Length:** 2.0s to 12.0s.
- **Target Duration:** 300 seconds (5 minutes).
- **Normalization:** -20 dBFS.
