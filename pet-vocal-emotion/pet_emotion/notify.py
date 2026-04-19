"""Telegram notifier + inbound command poller.

Loads config from environment variables (TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID).
If either is missing, becomes a no-op — the server still runs without alerts.

Public surface:
    load_env_file(path)                      # populate os.environ from a .env
    TelegramNotifier(events, events_lock)    # instance binds to the server's deque
        .maybe_notify(event_dict)            # call on each new event (does cooldown)
        .send(text)                          # raw send
        .start_poll_loop()                   # spawns a daemon thread for /status etc.
"""
import datetime as dt
import json
import os
import threading
import time
import urllib.parse
import urllib.request
from collections import Counter
from typing import Callable, Deque, Optional

from .verdict import should_alert


INTERESTING = {"WARNING", "AGITATED", "DISTRESS"}

_EMOJI = {
    "WARNING": "🚨",
    "AGITATED": "🐕",
    "DISTRESS": "😿",
    "CALM": "🟢",
    "SILENT": "⚪",
}


def load_env_file(path: str) -> bool:
    """Minimal .env loader. Does NOT override already-set env vars. Returns True if the file was read."""
    if not os.path.isfile(path):
        return False
    with open(path, "r") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            os.environ.setdefault(k, v)
    return True


def _event_ts(event: dict) -> float:
    t = event.get("time", "")
    try:
        return dt.datetime.fromisoformat(t).timestamp()
    except Exception:
        return 0.0


class TelegramNotifier:
    def __init__(
        self,
        events: Deque[dict],
        events_lock: threading.Lock,
        token: Optional[str] = None,
        chat_id: Optional[str] = None,
        cooldown_s: int = 60,
    ):
        self.token = token or os.environ.get("TELEGRAM_BOT_TOKEN")
        self.chat_id = chat_id or os.environ.get("TELEGRAM_CHAT_ID")
        self.events = events
        self.events_lock = events_lock
        self.cooldown_s = cooldown_s
        self._last_notify: dict[str, float] = {}

    @property
    def enabled(self) -> bool:
        return bool(self.token and self.chat_id)

    def send(self, text: str) -> bool:
        if not self.enabled:
            return False
        try:
            data = urllib.parse.urlencode({
                "chat_id": self.chat_id,
                "text": text,
                "parse_mode": "HTML",
            }).encode()
            urllib.request.urlopen(
                f"https://api.telegram.org/bot{self.token}/sendMessage",
                data=data,
                timeout=10,
            ).read()
            return True
        except Exception as e:
            print(f"[telegram] send failed: {e}", flush=True)
            return False

    def maybe_notify(self, event: dict) -> None:
        if not self.enabled:
            return
        if not should_alert(event):
            return
        verdict = event.get("verdict", "")
        # dedupe key uses the specific label so WARNING-growl and AGITATED-bark
        # can coexist in cooldown windows
        key = event.get("specific_label") or verdict
        now = time.time()
        if now - self._last_notify.get(key, 0.0) < self.cooldown_s:
            return
        self._last_notify[key] = now

        emoji = _EMOJI.get(verdict, "🔔")
        text = (
            f"{emoji} <b>{verdict}</b>"
            + (f" — {event['verdict_detail']}" if event.get("verdict_detail") else "")
            + f"\nspecies: {event.get('species','?')}   arousal: {event.get('arousal', 0.0)}"
            + (f"\nsound: {event['specific']}" if event.get("specific") else "")
            + f"\ntime: {event.get('time','?')}"
        )
        self.send(text)

    def summarize_recent(self, window_s: int = 60) -> str:
        now = time.time()
        cutoff = now - window_s
        with self.events_lock:
            recent = [e for e in self.events if _event_ts(e) >= cutoff]

        if not recent:
            return f"No events in the last {window_s}s."

        verdicts = Counter(e.get("verdict", "?") for e in recent)
        specifics = Counter(e.get("specific", "-") for e in recent if e.get("specific"))
        interesting = sum(1 for e in recent if e.get("verdict") in INTERESTING)

        lines = [f"<b>Last {window_s}s</b>: {len(recent)} events"]
        lines.append("Verdicts: " + ", ".join(f"{v}:{c}" for v, c in verdicts.most_common()))
        if specifics:
            lines.append("Top sounds: " + ", ".join(f"{s}×{c}" for s, c in specifics.most_common(3)))

        if interesting == 0:
            lines.append("🟢 Pet seems calm.")
        elif interesting >= len(recent) * 0.5:
            lines.append("🔴 Pet seems agitated — most events were alerting.")
        else:
            lines.append("🟡 Occasional activity.")
        return "\n".join(lines)

    def start_poll_loop(self) -> Optional[threading.Thread]:
        if not self.enabled:
            return None
        t = threading.Thread(target=self._poll_loop, daemon=True, name="telegram-poll")
        t.start()
        return t

    def _poll_loop(self) -> None:
        last_update_id = 0
        while True:
            try:
                url = (
                    f"https://api.telegram.org/bot{self.token}/getUpdates"
                    f"?offset={last_update_id + 1}&timeout=25"
                )
                r = urllib.request.urlopen(url, timeout=35).read()
                data = json.loads(r)
                for u in data.get("result", []):
                    last_update_id = u["update_id"]
                    msg = u.get("message") or u.get("edited_message") or {}
                    chat = msg.get("chat") or {}
                    if str(chat.get("id")) != str(self.chat_id):
                        continue
                    text = (msg.get("text") or "").strip().lower()
                    self._handle_command(text)
            except Exception as e:
                print(f"[telegram] poll error: {e}", flush=True)
                time.sleep(5)

    def _handle_command(self, text: str) -> None:
        if text in ("/start", "/help"):
            self.send(
                "Commands:\n"
                "/status   — last 60s summary\n"
                "/status5m — last 5 min summary\n"
                "I'll also auto-alert on WARNING / AGITATED / DISTRESS (60s cooldown per type)."
            )
        elif text in ("/status", "status"):
            self.send(self.summarize_recent(60))
        elif text == "/status5m":
            self.send(self.summarize_recent(300))
        elif text:
            self.send("Unknown command. Try /help.")
