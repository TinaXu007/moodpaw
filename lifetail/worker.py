"""Background inference: recordings are queued by the HTTP handler and
processed here, so a slow model never blocks an upload. Recordings left in
status 'queued' (e.g. after a crash) are re-queued on start."""
import os
import queue
import threading
import time
import traceback
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import soundfile as sf

from .audio import analyze_activity
from .config import Config
from .db import Database
from .labels import affect_for


class Pipeline:
    """Runs one recording through: activity gate -> human speech filter -> cat model."""

    def __init__(self, cfg: Config, db: Database, analyzer=None, speech_filter=None):
        self.cfg, self.db = cfg, db
        self.analyzer = analyzer          # pet_emotion.PetAnalyzer (or a stub in tests)
        self.speech_filter = speech_filter  # pet_emotion.HumanSpeechFilter (or stub)

    def process(self, rec: dict, delete_rejected_audio: bool = True) -> dict:
        cfg = self.cfg
        path = rec.get("audio_path")
        base = dict(recording_id=rec["recording_id"], pet_id=rec["pet_id"], device_id=rec.get("device_id"),
                    ts=rec["ts"], model_version=cfg.model_version, source=rec.get("source"),
                    duration_s=rec.get("duration_s"))
        try:
            audio, sr = sf.read(path, dtype="float32", always_2d=True)
            audio = audio.mean(axis=1)
            act = analyze_activity(audio, sr, cfg.min_peak_dbfs, cfg.min_peak_over_floor_db)
            base["peak_dbfs"] = act.peak_dbfs
            if not act.active:
                obs = dict(base, kind="silent", affect="unknown", audio_path=None)
                self._drop_audio(rec, path, delete_rejected_audio)
            else:
                speech = float(self.speech_filter.speech_probability(audio - float(np.mean(audio)), sr))
                base["speech_prob"] = round(speech, 3)
                if speech >= cfg.human_speech_threshold:
                    # Privacy: never keep household conversation audio.
                    obs = dict(base, kind="human_speech", affect="unknown", audio_path=None)
                    self._drop_audio(rec, path, delete_rejected_audio)
                else:
                    r = self.analyzer.analyze_file(path, species="cat")
                    ce = r["cat_emotion"]
                    label, conf = ce["label"], float(ce["confidence"])
                    obs = dict(base, kind="pet_vocal", model_label=label, model_confidence=round(conf, 3),
                               affect=affect_for(label, conf, cfg.min_confidence),
                               arousal=round(float(r.get("arousal", 0.0)), 3),
                               per_class={k: round(v, 4) for k, v in ce.get("per_class", {}).items()},
                               audio_path=path)
            obs["obs_id"] = self.db.add_observation(**obs)
            self.db.set_recording_status(rec["recording_id"], "done")
            return obs
        except Exception as e:  # noqa: BLE001 - one bad clip must not kill the worker
            traceback.print_exc()
            self.db.add_observation(**dict(base, kind="error", affect="unknown"))
            self.db.set_recording_status(rec["recording_id"], "error", error=str(e)[:500])
            return dict(base, kind="error", error=str(e))

    def _drop_audio(self, rec: dict, path: str, delete: bool) -> None:
        if delete and path and Path(path).is_file() and Path(path).resolve().is_relative_to(self.cfg.audio_dir.resolve()):
            os.remove(path)
        self.db.set_recording_status(rec["recording_id"], "done", audio_path=None)


class InferenceWorker:
    def __init__(self, pipeline: Pipeline, on_observation: Optional[Callable[[dict], None]] = None,
                 maxsize: int = 200):
        self.pipeline = pipeline
        self.on_observation = on_observation
        self.q: "queue.Queue[str]" = queue.Queue(maxsize=maxsize)
        self.processed = 0
        self.started_at = time.time()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        for rec in self.pipeline.db.pending_recordings():
            self.submit(rec["recording_id"])
        self._thread = threading.Thread(target=self._run, daemon=True, name="lifetail-worker")
        self._thread.start()

    def submit(self, recording_id: str) -> bool:
        """Queue a recording. False if the queue is full (it stays 'queued' in the DB
        and will be picked up on the next restart)."""
        try:
            self.q.put_nowait(recording_id)
            return True
        except queue.Full:
            return False

    def _run(self) -> None:
        while True:
            rid = self.q.get()
            rec = self.pipeline.db.get_recording(rid)
            if not rec or rec["status"] != "queued":
                continue
            obs = self.pipeline.process(rec)
            self.processed += 1
            print(f"[worker] {rid}: {obs.get('kind')} {obs.get('model_label') or ''} "
                  f"{obs.get('model_confidence') or ''} affect={obs.get('affect')}", flush=True)
            if self.on_observation:
                try:
                    self.on_observation(obs)
                except Exception:  # noqa: BLE001
                    traceback.print_exc()
