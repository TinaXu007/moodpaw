"""Human speech filter using Silero VAD.

Silero VAD is a ~1MB PyTorch model specifically trained on human speech.
We use it as an early gate on the server: if incoming audio is detected
as human speech, skip the pet analyzer entirely and drop the clip.

Usage:
    from pet_emotion.human_filter import HumanSpeechFilter
    hf = HumanSpeechFilter()      # downloads model on first use, cached thereafter
    prob = hf.speech_probability(audio_f32, sample_rate=16000)
    if prob > 0.5:
        # reject as human speech
"""
from __future__ import annotations

import os
import threading
from typing import Optional

import numpy as np
import torch


VAD_SAMPLE_RATE = 16000  # Silero VAD only supports 8k or 16k


class HumanSpeechFilter:
    """Lazy-loaded wrapper around snakers4/silero-vad.

    Thread-safe: lock around the torch.hub download/inference; VAD is CPU-only
    and very fast (<50ms on a 5s 16kHz clip).
    """

    _lock = threading.Lock()

    def __init__(self, threshold: float = 0.5, min_speech_ms: int = 250):
        self.threshold = threshold
        self.min_speech_ms = min_speech_ms
        self._model = None
        self._get_speech_timestamps = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            torch.set_num_threads(1)
            model, utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                trust_repo=True,
                verbose=False,
            )
            # utils is a tuple; first element is get_speech_timestamps
            self._model = model
            self._get_speech_timestamps = utils[0]

    @staticmethod
    def _resample_to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
        if sr == VAD_SAMPLE_RATE:
            return audio
        n_src = audio.shape[0]
        n_tgt = int(round(n_src * VAD_SAMPLE_RATE / sr))
        t_src = np.linspace(0, 1, n_src, endpoint=False)
        t_tgt = np.linspace(0, 1, n_tgt, endpoint=False)
        return np.interp(t_tgt, t_src, audio).astype(np.float32)

    def speech_probability(self, audio: np.ndarray, sample_rate: int) -> float:
        """Return fraction of the clip detected as human speech in [0, 1].

        0.0 = no speech detected; 1.0 = entire clip is speech.
        Callers can threshold (default 0.5) to classify.
        """
        self._ensure_loaded()
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        audio = audio.astype(np.float32)
        audio = self._resample_to_16k(audio, sample_rate)

        peak = float(np.max(np.abs(audio)) + 1e-8)
        if peak > 1.0:
            audio = audio / peak

        tensor = torch.from_numpy(audio)
        with torch.no_grad():
            timestamps = self._get_speech_timestamps(
                tensor,
                self._model,
                sampling_rate=VAD_SAMPLE_RATE,
                threshold=self.threshold,
                min_speech_duration_ms=self.min_speech_ms,
            )
        if not timestamps:
            return 0.0
        speech_samples = sum(int(t["end"]) - int(t["start"]) for t in timestamps)
        total_samples = len(audio)
        return speech_samples / max(total_samples, 1)

    def is_human_speech(self, audio: np.ndarray, sample_rate: int) -> bool:
        return self.speech_probability(audio, sample_rate) >= self.threshold
