"""LifeTail configuration. Everything comes from environment variables
(loaded from telegram.env / .env by the server) so nothing secret lives in code."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


class Config:
    def __init__(self) -> None:
        self.data_dir = Path(_env("LIFETAIL_DATA_DIR", str(ROOT / "data")))
        self.db_path = self.data_dir / "lifetail.db"
        self.audio_dir = self.data_dir / "audio"

        self.pet_id = _env("PET_ID", "cat_001")
        self.pet_name = _env("PET_NAME", "your cat")
        self.species = "cat"

        # Activity gate (applied after DC-offset removal).
        self.min_peak_dbfs = _float("LIFETAIL_MIN_PEAK_DBFS", -40.0)
        self.min_peak_over_floor_db = _float("LIFETAIL_MIN_PEAK_OVER_FLOOR_DB", 8.0)
        self.human_speech_threshold = _float("LIFETAIL_HUMAN_SPEECH_THRESHOLD", 0.5)
        # Below this model confidence the emotional estimate is reported as "unknown".
        self.min_confidence = _float("LIFETAIL_MIN_CONFIDENCE", 0.6)

        # Alerts: N distress-associated observations within W minutes, then cooldown.
        self.alert_min_count = int(_float("LIFETAIL_ALERT_MIN_COUNT", 2))
        self.alert_window_min = _float("LIFETAIL_ALERT_WINDOW_MIN", 5)
        self.alert_cooldown_min = _float("LIFETAIL_ALERT_COOLDOWN_MIN", 10)
        # A device is "connected" if it was heard from within this many minutes.
        self.device_online_min = _float("LIFETAIL_DEVICE_ONLINE_MIN", 10)

        # Device auth for /api/v1/*. Empty = no token required (dev only).
        self.device_token = _env("LIFETAIL_DEVICE_TOKEN", "")
        # Old MoodPaw firmware posts to /upload_audio without a token.
        self.allow_legacy_upload = _env("LIFETAIL_ALLOW_LEGACY_UPLOAD", "1") == "1"
        self.max_upload_bytes = int(_float("LIFETAIL_MAX_UPLOAD_MB", 5) * 1024 * 1024)
        self.max_duration_s = _float("LIFETAIL_MAX_DURATION_S", 30)

        self.telegram_token = _env("TELEGRAM_BOT_TOKEN", "")
        self.telegram_chat_id = _env("TELEGRAM_CHAT_ID", "")
        allowed = _env("TELEGRAM_ALLOWED_USER_IDS", "") or self.telegram_chat_id
        self.telegram_allowed = {s.strip() for s in allowed.split(",") if s.strip()}
        self.telegram_enabled = (
            _env("LIFETAIL_TELEGRAM", "1") == "1"
            and bool(self.telegram_token and self.telegram_chat_id)
        )

        self.model_version = "moodpaw-baseline-m5+e2v"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.audio_dir.mkdir(parents=True, exist_ok=True)
