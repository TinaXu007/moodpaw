"""Restricted, read-only tools the assistant may call (spec §10.4).

They return plain dicts built from the SQLite memory. No SQL, shell or file
access is exposed to the conversational layer beyond these functions.
"""
import os
import shutil
import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from .config import Config
from .db import Database

DAY = 86400


def _day_start(ts: float) -> float:
    d = datetime.fromtimestamp(ts)
    return datetime(d.year, d.month, d.day).timestamp()


class Tools:
    def __init__(self, cfg: Config, db: Database, worker=None, started_at: Optional[float] = None,
                 model_ready: bool = True):
        self.cfg, self.db, self.worker = cfg, db, worker
        self.started_at = started_at or time.time()
        self.model_ready = model_ready

    # ----- events -----
    def get_recent_events(self, pet_id: str, limit: int = 5) -> list:
        return self.db.observations(pet_id, limit=limit)

    def get_events_by_date(self, pet_id: str, start: float, end: float) -> list:
        return self.db.observations(pet_id, start=start, end=end, newest_first=False)

    def get_latest_audio(self, pet_id: str) -> Optional[dict]:
        for o in self.db.observations(pet_id, limit=20):
            if o.get("audio_path") and Path(o["audio_path"]).is_file():
                return o
        return None

    # ----- summaries -----
    def _summarize(self, obs: list) -> dict:
        labels = Counter(o["model_label"] for o in obs if o.get("model_label"))
        affects = Counter(o["affect"] for o in obs)
        hours = Counter(datetime.fromtimestamp(o["ts"]).hour for o in obs)
        return {"count": len(obs), "labels": dict(labels.most_common()), "affects": dict(affects),
                "hours": dict(sorted(hours.items())),
                "first": min((o["ts"] for o in obs), default=None),
                "last": max((o["ts"] for o in obs), default=None)}

    def get_daily_summary(self, pet_id: str, day_ts: Optional[float] = None) -> dict:
        start = _day_start(day_ts or time.time())
        obs = self.get_events_by_date(pet_id, start, start + DAY)
        s = self._summarize(obs)
        s["date"] = datetime.fromtimestamp(start).strftime("%a %b %d")
        s["rejected"] = self._rejected(pet_id, start, start + DAY)
        return s

    def _rejected(self, pet_id: str, start: float, end: float) -> dict:
        rows = self.db.observations(pet_id, start=start, end=end, kinds=("human_speech", "silent"))
        return dict(Counter(r["kind"] for r in rows))

    def get_weekly_summary(self, pet_id: str) -> dict:
        today = _day_start(time.time())
        days = []
        for i in range(6, -1, -1):
            start = today - i * DAY
            obs = self.get_events_by_date(pet_id, start, start + DAY)
            any_rec = self.db.observations(pet_id, start=start, end=start + DAY, kinds=None, limit=1)
            days.append({"date": datetime.fromtimestamp(start).strftime("%a %m/%d"), "count": len(obs),
                         "distress": sum(o["affect"] == "possible_distress" for o in obs),
                         "device_heard": bool(any_rec)})
        week_obs = self.get_events_by_date(pet_id, today - 6 * DAY, today + DAY)
        return {"days": days, **self._summarize(week_obs)}

    def get_emotion_history(self, pet_id: str, start: float, end: float) -> dict:
        obs = self.get_events_by_date(pet_id, start, end)
        return {"affects": dict(Counter(o["affect"] for o in obs)), "count": len(obs),
                "recent": obs[-5:]}

    def compare_behavior(self, pet_id: str, period: str = "today") -> dict:
        """Today vs. the personal baseline: average per day over earlier days that have data.
        Days with no recordings at all are excluded, because silence from an offline
        device is not the same as a quiet cat."""
        today = _day_start(time.time())
        today_obs = self.get_events_by_date(pet_id, today, today + DAY)
        all_obs = self.db.observations(pet_id, end=today, kinds=None, newest_first=False)
        heard_days = {_day_start(o["ts"]) for o in all_obs}
        vocal = [o for o in all_obs if o["kind"] == "pet_vocal"]
        n_days = len(heard_days)
        base = (len(vocal) / n_days) if n_days else None
        base_distress = (sum(o["affect"] == "possible_distress" for o in vocal) / n_days) if n_days else None
        return {"today_count": len(today_obs),
                "today_distress": sum(o["affect"] == "possible_distress" for o in today_obs),
                "baseline_per_day": base, "baseline_distress_per_day": base_distress,
                "baseline_days": n_days,
                "baseline_from": min(heard_days) if heard_days else None}

    # ----- digital twin -----
    def get_digital_twin(self, pet_id: str) -> dict:
        pet = next((p for p in self.db.list_pets() if p["pet_id"] == pet_id), {"name": self.cfg.pet_name})
        obs = self.db.observations(pet_id, newest_first=False)
        s = self._summarize(obs)
        days = {_day_start(o["ts"]) for o in obs}
        peaks = [o["peak_dbfs"] for o in obs if o.get("peak_dbfs") is not None]
        durs = [o["duration_s"] for o in obs if o.get("duration_s")]
        top_hours = sorted(s["hours"].items(), key=lambda kv: -kv[1])[:3]
        with self.db.connect() as c:
            memories = c.execute("SELECT COUNT(*) FROM memories WHERE pet_id=?", (pet_id,)).fetchone()[0]
        return {"name": pet.get("name"), "species": pet.get("species", "cat"),
                "observations": s["count"], "days_observed": len(days),
                "first_seen": s["first"], "last_seen": s["last"],
                "label_distribution": s["labels"], "affect_distribution": s["affects"],
                "top_hours": top_hours,
                "avg_peak_dbfs": round(sum(peaks) / len(peaks), 1) if peaks else None,
                "avg_clip_s": round(sum(durs) / len(durs), 1) if durs else None,
                "saved_audio": sum(1 for o in obs if o.get("audio_path")),
                "kept_memories": memories}

    # ----- status / device -----
    def get_device_status(self, device_id: Optional[str] = None) -> dict:
        devs = self.db.get_devices()
        if device_id:
            devs = [d for d in devs if d["device_id"] == device_id]
        now = time.time()
        for d in devs:
            last = max(d.get("last_upload") or 0, d.get("last_heartbeat") or 0) or None
            d["last_contact"] = last
            d["online"] = bool(last and now - last < self.cfg.device_online_min * 60)
        du = shutil.disk_usage(str(self.cfg.data_dir))
        server = {"uptime_s": int(now - self.started_at), "model_ready": self.model_ready,
                  "disk_free_gb": round(du.free / 1e9, 1),
                  "queue": self.worker.q.qsize() if self.worker else 0,
                  "load": round(os.getloadavg()[0], 2) if hasattr(os, "getloadavg") else None,
                  "temp_c": _jetson_temp()}
        return {"devices": devs, "server": server}

    def get_pet_status(self, pet_id: str) -> dict:
        last = self.db.observations(pet_id, limit=1)
        hour = self.db.observations(pet_id, start=time.time() - 3600)
        return {"latest": last[0] if last else None, "last_hour_count": len(hour),
                "last_hour_distress": sum(o["affect"] == "possible_distress" for o in hour),
                "device": self.get_device_status()}


def _jetson_temp() -> Optional[float]:
    """CPU temperature on Linux/Jetson thermal zones; None elsewhere (e.g. macOS)."""
    temps = []
    for p in Path("/sys/devices/virtual/thermal").glob("thermal_zone*/temp"):
        try:
            temps.append(int(p.read_text().strip()) / 1000)
        except (OSError, ValueError):
            pass
    return round(max(temps), 1) if temps else None
