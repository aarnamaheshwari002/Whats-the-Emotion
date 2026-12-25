# What's That Emotion?

An end-to-end **Speech Emotion Recognition (SER)** web application that listens to voice recordings, adaptively cleans background noise or music, predicts the speaker's emotional tone across 7 emotions, and visualizes the cleaned acoustic signal with a Mel spectrogram.

## Features

* **Audio Input & Playback:** Upload audio files (`.wav`, `.mp3`, `.m4a`, `.aac`, `.ogg`, `.flac`, `.webm`, and more) or record directly from your microphone in the browser.

* **Adaptive Two-Stage Audio Cleaning:**

  * **Background Music Detection & Removal:** Uses MIT's **Audio Spectrogram Transformer (`MIT/ast-finetuned-audioset-10-10-0.4593`)** to detect music probability. If music is detected (`>= 0.15`), routes audio through Meta's **Demucs (`htdemucs`)** to isolate the vocal stem.

  * **Steady Noise Reduction:** Estimates Signal-to-Noise Ratio (SNR in dB) via RMS loudness percentiles on untrimmed audio. If the clip is noisy, cleans it with Facebook's **DNS64** speech denoiser.

  * **Clean Pass-Through:** Leaves already-clean speech untouched to preserve natural vocal tone and reduce latency.

* **Voice Activity Detection (VAD):** Two-stage check using peak silence detection and **Silero VAD** to reject silent, noise-only, or music-only clips.

* **Wav2Vec2 Emotion Classification:** Predicts 7 unified emotions—**Angry**, **Disgust**, **Fearful**, **Happy**, **Neutral**, **Sad**, and **Surprised**—with confidence scores sorted from highest to lowest.

* **Mel Spectrogram Visualization:** Generates a 128-band log-power Mel spectrogram (Base64-encoded PNG) from the cleaned 16 kHz signal.

* **Session History & Controls:** View recent predictions, inspect previous spectrograms/charts, delete individual recordings, or clear session history.

## Pretrained Models

This project builds on the following pretrained models from Hugging Face:

* **Emotion Recognition (Base Model):** [`Dpngtm/wav2vec2-emotion-recognition`](https://huggingface.co/Dpngtm/wav2vec2-emotion-recognition) — Pretrained Wav2Vec2 speech emotion recognition model (8 raw classes mapped to 7 UI emotions, with `calm` + `neutral` merged into `Neutral`).

* **Background Music Detection:** [`MIT/ast-finetuned-audioset-10-10-0.4593`](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) — Audio Spectrogram Transformer (AST) fine-tuned on AudioSet to detect background music probability before routing to Demucs.

## Architecture & Tech Stack

| Layer | Technologies | 
| ----- | ----- | 
| **Frontend** | HTML,  CSS,  JavaScript  | 
| **Backend API** | FastAPI, Uvicorn, Pydantic, Python-dotenv, Sentry SDK (optional) | 
| **Audio Pipeline** | Librosa, SoundFile, NumPy, Matplotlib, FFmpeg / `imageio-ffmpeg`, Silero VAD | 
| **ML Models** | PyTorch, Hugging Face Transformers (`Wav2Vec2`), MIT AST (AudioSet), Meta Demucs (`htdemucs`), Facebook DNS64 Denoiser | 
| **Deployment** | Modal | 

## Project Structure

```
whats_that_emotion_final/
├── frontend/
│   ├── index.html              # Single-page web UI (upload, record, results & history)
│   └── app.js                  # Mic recording, API calls, animations & playback logic
├── models/                     # Saved fine-tuned Wav2Vec2 model files
├── logs/                       # Auto-generated runtime & error logs (error.log)
├── audio_processor2.py         # Adaptive cleaning (AST, Demucs, DNS64) & Mel spectrogram
├── vocal_separator.py          # Demucs (htdemucs) vocal stem separator
├── emotion_model.py            # Wav2Vec2 inference wrapper, label mapping & calibration
├── surprise_probe.joblib       # Trained scikit-learn probe for "Surprised" calibration
├── server.py                   # FastAPI server (POST /predict, validation, rate limiting)
├── modal_app.py                # Serverless deployment entrypoint for Modal
├── Dockerfile                  # Container configuration (e.g., Hugging Face Spaces)
├── requirements.txt            # Python dependencies
├── .gitignore                  # Git ignore rules
└── README.md                   # Project documentation

```