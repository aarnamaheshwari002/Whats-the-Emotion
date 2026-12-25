#with denoiser and demucs
#different for static background noise and musical background noise

import base64
import io

import librosa
import librosa.display
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

matplotlib.use("Agg")

NOISE_SNR_THRESHOLD_DB = 20.0   #below this noisy
MUSIC_THRESHOLD = 0.15          #above this has music
ENABLE_MUSIC_REMOVAL = True
ENABLE_DENOISING = True

_denoiser = None
_music_tagger = None


def _get_denoiser():
    global _denoiser
    if _denoiser is None:
        from denoiser import pretrained
        print("Loading Facebook DNS64 denoiser...")
        _denoiser = pretrained.dns64().eval()
    return _denoiser


def _get_music_tagger():
    global _music_tagger
    if _music_tagger is None:
        from transformers import pipeline
        print("Loading AudioSet tagger (music detection)...")
        _music_tagger = pipeline(
            "audio-classification",
            model="MIT/ast-finetuned-audioset-10-10-0.4593",
            top_k=20,
        )
    return _music_tagger


def estimate_snr_db(speech: np.ndarray) -> float:
    """Rough gap between loud (speech) and quiet (background) parts, in dB.
    Must be measured on UNTRIMMED audio so the pauses are still there."""
    rms = librosa.feature.rms(y=speech, frame_length=1024, hop_length=256)[0]
    db = 20 * np.log10(rms + 1e-8)
    return float(np.percentile(db, 95) - np.percentile(db, 10))


def music_probability(speech: np.ndarray) -> float:
    """Highest score among AudioSet labels that mention music."""
    results = _get_music_tagger()(speech.astype(np.float32))
    scores = [r["score"] for r in results if "music" in r["label"].lower()]
    return float(max(scores)) if scores else 0.0


def _normalize(y: np.ndarray) -> np.ndarray:
    return y / (np.max(np.abs(y)) + 1e-8) * 0.9


def load_and_clean_audio(audio_source, target_sr: int = 16000, return_report: bool = False):
    speech, _ = librosa.load(audio_source, sr=target_sr, mono=True)

    # Measure BEFORE trimming, so background level is still visible
    snr_db = estimate_snr_db(speech)
    music_p = music_probability(speech) if ENABLE_MUSIC_REMOVAL else 0.0

    steps = []
    if ENABLE_MUSIC_REMOVAL and music_p >= MUSIC_THRESHOLD:
        from vocal_separator import separate_voice
        speech = separate_voice(audio_source, target_sr=target_sr)
        steps.append("music_removed")
    elif ENABLE_DENOISING and snr_db < NOISE_SNR_THRESHOLD_DB:
        speech = _normalize(librosa.effects.trim(speech, top_db=30)[0]) if len(speech) else speech
        wav = torch.from_numpy(speech).float().unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            speech = _get_denoiser()(wav)[0, 0].cpu().numpy()
        steps.append("denoised")

    speech, _ = librosa.effects.trim(speech, top_db=30)
    if len(speech) == 0:
        report = {"snr_db": round(snr_db, 1), "music_probability": round(music_p, 2), "steps": steps}
        return (speech, 0.0, report) if return_report else (speech, 0.0)

    speech = _normalize(speech)
    duration = round(len(speech) / target_sr, 2)
    report = {
        "snr_db": round(snr_db, 1),
        "music_probability": round(music_p, 2),
        "steps": steps or ["none (audio left untouched)"],
    }
    return (speech, duration, report) if return_report else (speech, duration)


def generate_mel_spectrogram_base64(speech: np.ndarray, sr: int = 16000) -> str:
    mel_power = librosa.feature.melspectrogram(y=speech, sr=sr, n_mels=128)
    mel_db = librosa.power_to_db(mel_power, ref=np.max)

    fig, ax = plt.subplots(figsize=(8, 3.2))
    img = librosa.display.specshow(mel_db, sr=sr, x_axis="time", y_axis="mel", cmap="magma", ax=ax)
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title("Mel Spectrogram (dB)")
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)

    return base64.b64encode(buf.read()).decode("utf-8")