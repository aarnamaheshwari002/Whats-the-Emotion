
import librosa
import numpy as np
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model

print("Loading Demucs (htdemucs)...")
_demucs = get_model("htdemucs").eval()
_DEMUCS_SR = _demucs.samplerate  # 44100


def separate_voice(audio_source, target_sr: int = 16000) -> np.ndarray:
    """Load a file, strip music/noise, return mono float32 audio at target_sr."""
    y, _ = librosa.load(audio_source, sr=_DEMUCS_SR, mono=True)

    mix = torch.from_numpy(y).float()[None, None, :].repeat(1, 2, 1)  # (1, 2, T) fake stereo
    ref = mix.mean(dim=1, keepdim=True)
    mean, std = ref.mean(), ref.std() + 1e-8
    mix = (mix - mean) / std

    with torch.no_grad():
        sources = apply_model(_demucs, mix, device="cpu", split=True, overlap=0.25)[0]

    vocals = sources[_demucs.sources.index("vocals")] * std + mean  # (2, T)
    vocals = vocals.mean(dim=0).numpy()

    return librosa.resample(vocals, orig_sr=_DEMUCS_SR, target_sr=target_sr)