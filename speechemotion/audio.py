"""Loading audio from anything (wav, mp3, m4a, ogg, flac, video files) as 16 kHz mono float32."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

SR = 16000


def _ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def load_audio(path: str | Path) -> np.ndarray:
    """Read a file and return 16 kHz mono float32 in [-1, 1]."""
    path = str(path)
    try:
        import soundfile as sf

        y, sr = sf.read(path, dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        return resample(y, sr)
    except Exception:
        pass
    ff = _ffmpeg()      # mp3 / m4a / aac / video: let ffmpeg decode and resample
    if ff is None:
        raise RuntimeError(f"Cannot read {path}: install ffmpeg (or pip install imageio-ffmpeg)")
    raw = subprocess.run([ff, "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def resample(y: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR:
        return y.astype(np.float32)
    import librosa

    return librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=SR)


def trim_silence(y: np.ndarray, top_db: float = 35, pad: float = 0.1) -> np.ndarray:
    """Cut leading and trailing silence (as done for the training clips), keeping `pad` seconds."""
    import librosa

    if len(y) < SR // 10:
        return y
    _, (s, e) = librosa.effects.trim(y, top_db=top_db)
    p = int(pad * SR)
    return y[max(0, s - p):min(len(y), e + p)]


def is_silent(y: np.ndarray, threshold_db: float = -45) -> bool:
    rms = np.sqrt(np.mean(y ** 2) + 1e-12)
    return 20 * np.log10(rms) < threshold_db
