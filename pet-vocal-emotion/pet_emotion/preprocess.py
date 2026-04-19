"""Audio preprocessing for noisy real-world capture.

Pipeline: high-pass filter -> peak normalize -> voice activity detection.

Training data (cat-alan, emotion2vec, Kaggle dog-voice) are clean foreground
recordings. Real microphones pick up fan noise, HVAC, distant speech.
Without preprocessing the model will happily classify a fridge hum.
"""
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.signal import butter, sosfiltfilt


@dataclass
class PreprocessResult:
    audio: np.ndarray
    sample_rate: int
    has_voice_activity: bool
    rms_db: float
    active_start: Optional[int]
    active_end: Optional[int]


def highpass(audio: np.ndarray, sample_rate: int, cutoff_hz: float = 80.0, order: int = 4) -> np.ndarray:
    """Remove rumble, HVAC, cable noise below cutoff_hz."""
    sos = butter(order, cutoff_hz, btype="highpass", fs=sample_rate, output="sos")
    return sosfiltfilt(sos, audio).astype(np.float32)


def peak_normalize(audio: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    """Scale so max absolute value matches target_peak. Matches training loudness."""
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-8:
        return audio.astype(np.float32)
    return (audio / peak * target_peak).astype(np.float32)


def _frame_rms_db(audio: np.ndarray, frame_len: int, hop: int) -> np.ndarray:
    n_frames = max(0, 1 + (len(audio) - frame_len) // hop)
    if n_frames == 0:
        rms = float(np.sqrt(np.mean(audio ** 2) + 1e-12))
        return np.array([20 * np.log10(rms + 1e-8)], dtype=np.float32)
    out = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        s = i * hop
        frame = audio[s:s + frame_len]
        rms = float(np.sqrt(np.mean(frame ** 2) + 1e-12))
        out[i] = 20 * np.log10(rms + 1e-8)
    return out


def detect_voice_activity(
    audio: np.ndarray,
    sample_rate: int,
    threshold_db: float = -40.0,
    min_active_ms: int = 300,
    frame_ms: int = 25,
    hop_ms: int = 10,
) -> Tuple[bool, Optional[int], Optional[int], float]:
    """Detect whether an above-threshold sound event exists.

    Returns (is_active, active_start_sample, active_end_sample, overall_rms_db).
    active_start/end span the union of active frames (not just the peak).
    """
    frame_len = int(sample_rate * frame_ms / 1000)
    hop = int(sample_rate * hop_ms / 1000)
    db = _frame_rms_db(audio, frame_len, hop)
    active = db > threshold_db

    min_frames = max(1, int(min_active_ms / hop_ms))
    if active.sum() < min_frames:
        overall = float(20 * np.log10(np.sqrt(np.mean(audio ** 2) + 1e-12) + 1e-8))
        return False, None, None, overall

    idx = np.nonzero(active)[0]
    start = int(idx[0] * hop)
    end = int(min(len(audio), idx[-1] * hop + frame_len))
    overall = float(20 * np.log10(np.sqrt(np.mean(audio ** 2) + 1e-12) + 1e-8))
    return True, start, end, overall


def preprocess(
    audio: np.ndarray,
    sample_rate: int,
    do_highpass: bool = True,
    do_normalize: bool = True,
    do_vad: bool = True,
    vad_threshold_db: float = -40.0,
    min_active_ms: int = 300,
    trim_to_active: bool = False,
    pad_active_ms: int = 100,
) -> PreprocessResult:
    """One-shot preprocess. Call before feeding audio to the analyzer."""
    audio = audio.astype(np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    if do_highpass:
        audio = highpass(audio, sample_rate, cutoff_hz=80.0)

    has_va = True
    start: Optional[int] = None
    end: Optional[int] = None
    rms_db = 0.0

    if do_vad:
        has_va, start, end, rms_db = detect_voice_activity(
            audio, sample_rate,
            threshold_db=vad_threshold_db,
            min_active_ms=min_active_ms,
        )
        if has_va and trim_to_active and start is not None and end is not None:
            pad = int(sample_rate * pad_active_ms / 1000)
            s = max(0, start - pad)
            e = min(len(audio), end + pad)
            audio = audio[s:e]

    if do_normalize and has_va:
        audio = peak_normalize(audio)

    return PreprocessResult(
        audio=audio,
        sample_rate=sample_rate,
        has_voice_activity=has_va,
        rms_db=rms_db,
        active_start=start,
        active_end=end,
    )
