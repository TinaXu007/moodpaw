"""SQLite persistent memory for LifeTail.

One short-lived connection per call keeps it safe across the Flask threads,
the inference worker and the Telegram poller. WAL mode lets readers and the
writer work at the same time.
"""
import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Optional

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);

CREATE TABLE IF NOT EXISTS pets (
    pet_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    species TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS devices (
    device_id TEXT PRIMARY KEY,
    pet_id TEXT,
    firmware TEXT,
    first_seen REAL,
    last_heartbeat REAL,
    last_upload REAL,
    last_ip TEXT,
    rssi INTEGER,
    pending_uploads INTEGER
);

-- One row per uploaded audio clip.
-- status: queued -> done | error.  source: live | import | replay
CREATE TABLE IF NOT EXISTS recordings (
    recording_id TEXT PRIMARY KEY,
    device_id TEXT,
    pet_id TEXT,
    ts REAL NOT NULL,
    received_at REAL NOT NULL,
    duration_s REAL,
    sample_rate INTEGER,
    audio_path TEXT,
    status TEXT NOT NULL,
    source TEXT NOT NULL,
    error TEXT
);
CREATE INDEX IF NOT EXISTS idx_recordings_status ON recordings(status);

-- One AI inference result per recording.
-- kind: pet_vocal | silent | human_speech | error
-- affect: possible_distress | calm | other | unknown
CREATE TABLE IF NOT EXISTS observations (
    obs_id INTEGER PRIMARY KEY AUTOINCREMENT,
    recording_id TEXT UNIQUE,
    pet_id TEXT NOT NULL,
    device_id TEXT,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,
    model_label TEXT,
    model_confidence REAL,
    affect TEXT,
    arousal REAL,
    speech_prob REAL,
    peak_dbfs REAL,
    duration_s REAL,
    audio_path TEXT,
    model_version TEXT,
    per_class TEXT,
    source TEXT
);
CREATE INDEX IF NOT EXISTS idx_obs_pet_ts ON observations(pet_id, ts);

CREATE TABLE IF NOT EXISTS notifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pet_id TEXT,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    obs_ids TEXT
);
CREATE INDEX IF NOT EXISTS idx_notif_kind_ts ON notifications(kind, ts);

-- Recordings the owner chose to keep forever (future: /keep command).
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pet_id TEXT NOT NULL,
    obs_id INTEGER,
    ts REAL NOT NULL,
    note TEXT,
    audio_path TEXT
);
"""


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as c:
            c.executescript(SCHEMA)
            c.execute("INSERT OR REPLACE INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(str(self.path), timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ---------- pets / devices ----------
    def ensure_pet(self, pet_id: str, name: str, species: str) -> None:
        with self.connect() as c:
            c.execute(
                "INSERT INTO pets(pet_id, name, species, created_at) VALUES (?,?,?,?) "
                "ON CONFLICT(pet_id) DO UPDATE SET name=excluded.name",
                (pet_id, name, species, time.time()),
            )

    def list_pets(self) -> list:
        with self.connect() as c:
            return [dict(r) for r in c.execute("SELECT * FROM pets")]

    def touch_device(self, device_id: str, pet_id: str, *, upload: bool = False,
                     heartbeat: bool = False, ip: Optional[str] = None,
                     firmware: Optional[str] = None, rssi: Optional[int] = None,
                     pending: Optional[int] = None) -> None:
        now = time.time()
        with self.connect() as c:
            c.execute(
                "INSERT INTO devices(device_id, pet_id, first_seen) VALUES (?,?,?) "
                "ON CONFLICT(device_id) DO NOTHING",
                (device_id, pet_id, now),
            )
            sets, vals = [], []
            if upload:
                sets.append("last_upload=?"); vals.append(now)
            if heartbeat:
                sets.append("last_heartbeat=?"); vals.append(now)
            for col, v in (("last_ip", ip), ("firmware", firmware), ("rssi", rssi), ("pending_uploads", pending)):
                if v is not None:
                    sets.append(f"{col}=?"); vals.append(v)
            if sets:
                c.execute(f"UPDATE devices SET {', '.join(sets)} WHERE device_id=?", (*vals, device_id))

    def get_devices(self, pet_id: Optional[str] = None) -> list:
        with self.connect() as c:
            if pet_id:
                rows = c.execute("SELECT * FROM devices WHERE pet_id=? ORDER BY last_upload DESC", (pet_id,))
            else:
                rows = c.execute("SELECT * FROM devices ORDER BY last_upload DESC")
            return [dict(r) for r in rows]

    # ---------- recordings ----------
    def recording_exists(self, recording_id: str) -> bool:
        with self.connect() as c:
            return c.execute("SELECT 1 FROM recordings WHERE recording_id=?", (recording_id,)).fetchone() is not None

    def add_recording(self, **r) -> bool:
        """Insert a recording. Returns False if the recording_id already exists (duplicate)."""
        r.setdefault("received_at", time.time())
        r.setdefault("status", "queued")
        cols = ",".join(r)
        try:
            with self.connect() as c:
                c.execute(f"INSERT INTO recordings({cols}) VALUES ({','.join('?' * len(r))})", tuple(r.values()))
            return True
        except sqlite3.IntegrityError:
            return False

    def set_recording_status(self, recording_id: str, status: str, error: Optional[str] = None,
                             audio_path: Optional[str] = "__keep__") -> None:
        with self.connect() as c:
            if audio_path == "__keep__":
                c.execute("UPDATE recordings SET status=?, error=? WHERE recording_id=?", (status, error, recording_id))
            else:
                c.execute("UPDATE recordings SET status=?, error=?, audio_path=? WHERE recording_id=?",
                          (status, error, audio_path, recording_id))

    def get_recording(self, recording_id: str) -> Optional[dict]:
        with self.connect() as c:
            r = c.execute("SELECT * FROM recordings WHERE recording_id=?", (recording_id,)).fetchone()
            return dict(r) if r else None

    def pending_recordings(self) -> list:
        with self.connect() as c:
            return [dict(r) for r in c.execute("SELECT * FROM recordings WHERE status='queued' ORDER BY ts")]

    # ---------- observations ----------
    def add_observation(self, **o) -> int:
        if isinstance(o.get("per_class"), dict):
            o["per_class"] = json.dumps(o["per_class"])
        cols = ",".join(o)
        with self.connect() as c:
            cur = c.execute(
                f"INSERT OR REPLACE INTO observations({cols}) VALUES ({','.join('?' * len(o))})", tuple(o.values())
            )
            return int(cur.lastrowid)

    def observations(self, pet_id: str, start: Optional[float] = None, end: Optional[float] = None,
                     kinds: Optional[Iterable[str]] = ("pet_vocal",), limit: Optional[int] = None,
                     newest_first: bool = True) -> list:
        q, vals = "SELECT * FROM observations WHERE pet_id=?", [pet_id]
        if start is not None:
            q += " AND ts>=?"; vals.append(start)
        if end is not None:
            q += " AND ts<?"; vals.append(end)
        if kinds:
            kinds = list(kinds)
            q += f" AND kind IN ({','.join('?' * len(kinds))})"; vals.extend(kinds)
        q += " ORDER BY ts " + ("DESC" if newest_first else "ASC")
        if limit:
            q += " LIMIT ?"; vals.append(int(limit))
        with self.connect() as c:
            return [dict(r) for r in c.execute(q, vals)]

    def count_by_kind(self, pet_id: str, start: Optional[float] = None) -> dict:
        q, vals = "SELECT kind, COUNT(*) n FROM observations WHERE pet_id=?", [pet_id]
        if start is not None:
            q += " AND ts>=?"; vals.append(start)
        q += " GROUP BY kind"
        with self.connect() as c:
            return {r["kind"]: r["n"] for r in c.execute(q, vals)}

    def last_observation_any(self, pet_id: str) -> Optional[dict]:
        rows = self.observations(pet_id, kinds=None, limit=1)
        return rows[0] if rows else None

    # ---------- notifications ----------
    def add_notification(self, pet_id: str, kind: str, text: str, obs_ids: Iterable[int] = ()) -> None:
        with self.connect() as c:
            c.execute("INSERT INTO notifications(pet_id, ts, kind, text, obs_ids) VALUES (?,?,?,?,?)",
                      (pet_id, time.time(), kind, text, json.dumps(list(obs_ids))))

    def last_notification(self, kind: str, pet_id: Optional[str] = None) -> Optional[dict]:
        q, vals = "SELECT * FROM notifications WHERE kind=?", [kind]
        if pet_id:
            q += " AND pet_id=?"; vals.append(pet_id)
        with self.connect() as c:
            r = c.execute(q + " ORDER BY ts DESC LIMIT 1", vals).fetchone()
            return dict(r) if r else None
