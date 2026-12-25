import importlib
import logging
import mimetypes
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from silero_vad import get_speech_timestamps, load_silero_vad

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

PROJECT_ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
LOGS_DIR = PROJECT_ROOT / "logs"
LOGS_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "error.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("whats_that_emotion")

SENTRY_DSN = os.getenv("SENTRY_DSN", "").strip()
if SENTRY_DSN:
    try:
        import sentry_sdk
        sentry_sdk.init(
            dsn=SENTRY_DSN,
            traces_sample_rate=0.5,
            environment=os.getenv("APP_ENV", "production"),
        )
    except ImportError:
        logger.warning("SENTRY_DSN is set, but 'sentry-sdk' is not installed.")

if "vocal_separator" not in sys.modules:
    try:
        sys.modules["vocal_separator"] = importlib.import_module("vocal_separator_2")
    except ModuleNotFoundError:
        pass

from audio_processor2 import generate_mel_spectrogram_base64, load_and_clean_audio
from emotion_model import recognizer

app = FastAPI(title="What's That Emotion? API")

NO_SPEECH_MESSAGE = "No valid speech detected. Please upload or record audio with a clear human voice."
SILENCE_PEAK = 0.01     
MIN_SPEECH_SEC = 0.3   
_vad_model = load_silero_vad(onnx=True)

def is_silent(wav_path: str) -> bool:
    """Checked on the original audio, because cleaning boosts the volume."""
    data, _ = sf.read(wav_path, dtype="float32")
    return data.size == 0 or float(np.max(np.abs(data))) < SILENCE_PEAK


def has_speech(speech: np.ndarray) -> bool:
    """Voice activity detection: rejects noise-only and music-only audio."""
    segments = get_speech_timestamps(torch.from_numpy(speech).float(), _vad_model, sampling_rate=16000)
    return sum(s["end"] - s["start"] for s in segments) >= MIN_SPEECH_SEC * 16000

RATE_LIMIT_MAX_REQUESTS = int(os.getenv("RATE_LIMIT_MAX_REQUESTS", "10"))
RATE_LIMIT_WINDOW_SEC = int(os.getenv("RATE_LIMIT_WINDOW_SEC", "60"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "25")) * 1024 * 1024
_request_history: dict[str, deque[float]] = defaultdict(deque)

ALLOWED_EXTENSIONS = {
    ".wav", ".mp3", ".m4a", ".aac", ".ogg", ".opus",
    ".flac", ".webm", ".mp4", ".wma", ".aiff", ".aif", ".caf", ".amr",
}


def _find_ffmpeg() -> str | None:
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def convert_to_wav(input_path: str, output_wav_path: str) -> None:
    """Convert any audio format (m4a, mp3, aac, ogg, webm, flac, etc.) to standard 44.1kHz mono WAV."""
    ffmpeg_bin = _find_ffmpeg()
    if ffmpeg_bin:
        result = subprocess.run(
            [ffmpeg_bin, "-y", "-i", input_path, "-ar", "44100", "-ac", "1", output_wav_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        if result.returncode == 0 and os.path.exists(output_wav_path) and os.path.getsize(output_wav_path) > 0:
            return
        logger.warning("FFmpeg conversion failed, trying fallback: %s", result.stderr[-250:])

    if os.path.exists("/usr/bin/afconvert"):
        result = subprocess.run(
            ["/usr/bin/afconvert", "-f", "WAVE", "-d", "LEI16@44100", "-c", "1", input_path, output_wav_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        if result.returncode == 0 and os.path.exists(output_wav_path) and os.path.getsize(output_wav_path) > 0:
            return

    try:
        data, sr = sf.read(input_path, always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        sf.write(output_wav_path, data, sr, subtype="PCM_16")
        if os.path.exists(output_wav_path) and os.path.getsize(output_wav_path) > 0:
            return
    except Exception:
        pass

    raise HTTPException(
        status_code=400,
        detail="Could not decode this audio format. Install 'imageio-ffmpeg' (pip install imageio-ffmpeg) and restart the server.",
    )


def check_rate_limit(client_ip: str) -> None:
    now = time.monotonic()
    timestamps = _request_history[client_ip]
    while timestamps and (now - timestamps[0]) > RATE_LIMIT_WINDOW_SEC:
        timestamps.popleft()

    if len(timestamps) >= RATE_LIMIT_MAX_REQUESTS:
        retry_after = max(1, int(RATE_LIMIT_WINDOW_SEC - (now - timestamps[0])))
        raise HTTPException(
            status_code=429,
            detail=f"You are analyzing audio too quickly. Please wait {retry_after} seconds and try again.",
            headers={"Retry-After": str(retry_after)},
        )
    timestamps.append(now)


class ClientErrorReport(BaseModel):
    message: str
    source: str = ""
    line: int = 0
    user_agent: str = ""


@app.post("/api/client-error")
async def log_client_error(report: ClientErrorReport, request: Request):
    client_ip = request.client.host if request.client else "unknown"
    logger.error(
        "Frontend Error [%s] %s (%s:%s) UA=%s",
        client_ip,
        report.message[:300],
        report.source[:120],
        report.line,
        report.user_agent[:120],
    )
    return {"status": "recorded"}


@app.post("/predict")
async def predict_emotion(request: Request, file: UploadFile = File(...)):
    client_ip = request.client.host if request.client else "unknown"
    check_rate_limit(client_ip)

    content_type = (file.content_type or "").lower()
    suffix = Path(file.filename or "").suffix.lower()
    if not suffix and content_type:
        suffix = mimetypes.guess_extension(content_type) or ".wav"
    if not suffix:
        suffix = ".wav"

    if suffix not in ALLOWED_EXTENSIONS and not content_type.startswith("audio/"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{suffix}'. Please upload an audio file (WAV, MP3, M4A, AAC, OGG, FLAC, or WEBM).",
        )

    raw_tmp_path = None
    wav_tmp_path = None
    try:
        content = await file.read()
        if not content:
            raise HTTPException(
                status_code=400,
                detail="The selected audio file is empty (0 bytes). Please choose another recording.",
            )
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File is too large. Please upload an audio clip smaller than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
            )

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as raw_tmp:
            raw_tmp.write(content)
            raw_tmp_path = raw_tmp.name

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as wav_tmp:
            wav_tmp_path = wav_tmp.name

        convert_to_wav(raw_tmp_path, wav_tmp_path)

        if is_silent(wav_tmp_path):
            raise HTTPException(status_code=400, detail=NO_SPEECH_MESSAGE)

        speech, duration, report = load_and_clean_audio(
            wav_tmp_path, target_sr=16000, return_report=True
        )
        if len(speech) == 0 or not has_speech(speech):
            raise HTTPException(status_code=400, detail=NO_SPEECH_MESSAGE)

        prediction = recognizer.predict(speech, sr=16000)

        spectrogram_b64 = generate_mel_spectrogram_base64(speech, sr=16000)

        return {
            "predicted_emotion": prediction["predicted_emotion"],
            "confidence_scores": prediction["confidence_scores"],
            "features": {
                "mel_spectrogram_base64": spectrogram_b64,
                "sample_rate": 16000,
                "n_mels": 128,
            },
            "metadata": {
                "filename": file.filename or "recording.wav",
                "duration_sec": duration,
                "snr_db": report["snr_db"],
                "music_probability": report["music_probability"],
                "cleaning_steps": report["steps"],
            },
        }
    except HTTPException:
        raise
    except Exception:
        logger.exception("Unhandled error while processing audio file '%s'", file.filename)
        raise HTTPException(
            status_code=500,
            detail="Something went wrong on our server while analyzing that audio clip. Please try a different file.",
        )
    finally:
        for path in (raw_tmp_path, wav_tmp_path):
            if path and os.path.exists(path):
                os.remove(path)


@app.exception_handler(404)
async def custom_404_handler(request: Request, exc: HTTPException):
    if request.url.path.startswith("/api/") or request.url.path == "/predict":
        return JSONResponse(status_code=404, content={"detail": "API endpoint not found."})
    not_found_page = FRONTEND_DIR / "404.html"
    if not_found_page.exists():
        return FileResponse(str(not_found_page), status_code=404)
    return JSONResponse(status_code=404, content={"detail": "Page not found."})


app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")