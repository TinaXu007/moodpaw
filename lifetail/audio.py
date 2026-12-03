"""Audio validation and lightweight signal checks."""
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf


class AudioError(ValueError):
    pass


def decode_upload(raw: bytes, sample_rate: int = 16000, bits: int = 16, channels: int = 1):
    """Turn an uploaded body into (float32 mono audio, sample_rate).

    Accepts a complete WAV file (what MoodPaw_audiosave.ino sends) or raw PCM
    described by X-Sample-Rate / X-Bits-Per-Sample / X-Channels headers.
    """
    if not raw:
        raise AudioError("empty body")
    if raw[:4] == b"RIFF":
        try:
            audio, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
        except Exception as e:  # noqa: BLE001 - surface any decode problem as a 400
            raise AudioError(f"invalid WAV: {e}")
        return audio.mean(axis=1).astype(np.float32), int(sr)
    if bits == 16:
        audio = np.frombuffer(raw[: len(raw) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768.0
    elif bits == 32:
        audio = np.frombuffer(raw[: len(raw) // 4 * 4], dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise AudioError(f"unsupported bits_per_sample {bits}")
    if channels > 1:
        audio = audio[: len(audio) // channels * channels].reshape(-1, channels).mean(axis=1)
    return audio, int(sample_rate)


@dataclass
class Activity:
    active: bool
    peak_dbfs: float      # loudest 50 ms frame, DC removed
    floor_dbfs: float     # 10th percentile frame = background level
    dc_offset: float


def analyze_activity(audio: np.ndarray, sr: int, min_peak_dbfs: float = -40.0,
                     min_over_floor_db: float = 8.0) -> Activity:
    """Is there a sound event in this clip, or just background / DC offset?

    The XIAO PDM mic adds a constant DC offset (about +0.04), which made the
    baseline model hallucinate confident labels on empty clips. We measure
    loudness only after removing it.
    """
    if audio.size < sr * 0.2:
        return Activity(False, -120.0, -120.0, 0.0)
    dc = float(audio.mean())
    x = audio - dc
    fl = max(1, int(sr * 0.05))
    n = len(x) // fl
    frames = x[: n * fl].reshape(n, fl)
    db = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)
    peak, floor = float(db.max()), float(np.percentile(db, 10))
    active = peak >= min_peak_dbfs and (peak - floor) >= min_over_floor_db
    return Activity(active, round(peak, 1), round(floor, 1), round(dc, 4))


def write_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    sf.write(str(path), np.clip(audio, -1, 1), sr, subtype="PCM_16")


def to_ogg_opus(wav_path: Path) -> bytes:
    """Encode a clip as OGG/Opus so Telegram shows it as a playable voice message."""
    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    audio = audio - audio.mean()
    peak = float(np.max(np.abs(audio)) + 1e-9)
    audio = audio / peak * 0.9  # playback only; stored audio is untouched
    if sr not in (8000, 12000, 16000, 24000, 48000):
        idx = np.linspace(0, len(audio) - 1, int(len(audio) * 48000 / sr))
        audio, sr = np.interp(idx, np.arange(len(audio)), audio).astype(np.float32), 48000
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="OGG", subtype="OPUS")
    return buf.getvalue()
