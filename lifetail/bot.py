"""Telegram bot: long polling (no public inbound port needed), an allowlist,
rate limiting, voice-message replies and proactive alerts."""
import json
import threading
import time
import traceback
import urllib.parse
import urllib.request
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Optional

from .assistant import AFFECT_TEXT, Assistant, fmt_time
from .audio import to_ogg_opus
from .config import Config
from .db import Database
from .labels import ALERT_LABELS, phrase_for

API = "https://api.telegram.org/bot{token}/{method}"


class TelegramBot:
    def __init__(self, cfg: Config, db: Database, assistant: Assistant):
        self.cfg, self.db, self.assistant = cfg, db, assistant
        self.enabled = cfg.telegram_enabled
        self._rate: "dict[str, deque]" = defaultdict(deque)
        self._lock = threading.Lock()

    # ---------- Telegram API ----------
    def _call(self, method: str, params: dict, timeout: int = 15) -> dict:
        data = urllib.parse.urlencode(params).encode()
        url = API.format(token=self.cfg.telegram_token, method=method)
        return json.loads(urllib.request.urlopen(url, data=data, timeout=timeout).read())

    def send(self, text: str, chat_id: Optional[str] = None) -> bool:
        if not self.enabled:
            print(f"[telegram disabled] {text}", flush=True)
            return False
        try:
            self._call("sendMessage", {"chat_id": chat_id or self.cfg.telegram_chat_id, "text": text,
                                       "parse_mode": "HTML", "disable_web_page_preview": "true"})
            return True
        except Exception as e:  # noqa: BLE001
            print(f"[telegram] send failed: {e}", flush=True)
            return False

    def send_voice(self, chat_id: str, wav_path: str, caption: str = "") -> bool:
        try:
            ogg = to_ogg_opus(Path(wav_path))
            boundary = uuid.uuid4().hex
            parts = []
            for k, v in (("chat_id", str(chat_id)), ("caption", caption)):
                parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="voice"; filename="cat.ogg"\r\n'
                         f"Content-Type: audio/ogg\r\n\r\n".encode() + ogg + b"\r\n")
            parts.append(f"--{boundary}--\r\n".encode())
            req = urllib.request.Request(API.format(token=self.cfg.telegram_token, method="sendVoice"),
                                         data=b"".join(parts),
                                         headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
            urllib.request.urlopen(req, timeout=30).read()
            return True
        except Exception as e:  # noqa: BLE001
            print(f"[telegram] sendVoice failed: {e}", flush=True)
            self.send("⚠️ Couldn't send the audio clip.", chat_id)
            return False

    # ---------- inbound ----------
    def start(self) -> None:
        if not self.enabled:
            print("telegram: disabled (--no-telegram, or TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID missing)", flush=True)
            return
        threading.Thread(target=self._poll_loop, daemon=True, name="telegram-poll").start()
        threading.Thread(target=self._device_watch, daemon=True, name="device-watch").start()
        print(f"telegram: enabled, allowlist={sorted(self.cfg.telegram_allowed)}", flush=True)

    def is_authorized(self, msg: dict) -> bool:
        chat = msg.get("chat") or {}
        user = msg.get("from") or {}
        allowed = self.cfg.telegram_allowed
        if chat.get("type") == "private":
            return str(user.get("id")) in allowed
        # Group chats only if the owner explicitly configured that chat id.
        return str(chat.get("id")) in allowed

    def _rate_ok(self, user_id: str, per_min: int = 20) -> bool:
        q, now = self._rate[user_id], time.time()
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= per_min:
            return False
        q.append(now)
        return True

    def handle_message(self, msg: dict) -> None:
        chat_id = str((msg.get("chat") or {}).get("id"))
        user_id = str((msg.get("from") or {}).get("id"))
        text = (msg.get("text") or "").strip()[:500]
        if not self.is_authorized(msg):
            print(f"[telegram] ignored message from unauthorized user {user_id} (chat {chat_id})", flush=True)
            return
        if not text:
            return
        if not self._rate_ok(user_id):
            self.send("Slow down a little — too many requests this minute.", chat_id)
            return
        print(f"[telegram] {user_id}: {text!r}", flush=True)
        reply = self.assistant.handle(text)
        self.send(reply.text, chat_id)
        if reply.audio_path:
            self.send_voice(chat_id, reply.audio_path, reply.audio_caption or "")

    def _poll_loop(self) -> None:
        offset = 0
        while True:
            try:
                url = API.format(token=self.cfg.telegram_token, method="getUpdates") + \
                    f"?offset={offset}&timeout=25&allowed_updates=%5B%22message%22%5D"
                data = json.loads(urllib.request.urlopen(url, timeout=35).read())
                for u in data.get("result", []):
                    offset = u["update_id"] + 1
                    msg = u.get("message")
                    if msg:
                        try:
                            self.handle_message(msg)
                        except Exception:  # noqa: BLE001
                            traceback.print_exc()
            except Exception as e:  # noqa: BLE001
                print(f"[telegram] poll error: {e}", flush=True)
                time.sleep(5)

    # ---------- proactive alerts ----------
    def on_observation(self, obs: dict) -> None:
        """Alert only on repeated, confident distress-associated vocalizations, with a cooldown."""
        if obs.get("kind") != "pet_vocal" or obs.get("model_label") not in ALERT_LABELS:
            return
        if obs.get("affect") != "possible_distress" or obs.get("source") == "import":
            return
        cfg = self.cfg
        with self._lock:
            last = self.db.last_notification("distress", cfg.pet_id)
            if last and time.time() - last["ts"] < cfg.alert_cooldown_min * 60:
                return
            recent = [o for o in self.db.observations(cfg.pet_id, start=obs["ts"] - cfg.alert_window_min * 60,
                                                      end=obs["ts"] + 1)
                      if o["model_label"] in ALERT_LABELS and o["affect"] == "possible_distress"]
            if len(recent) < cfg.alert_min_count:
                return
            text = (f"😿 <b>LifeTail alert</b>: {len(recent)} possible distress-associated vocalizations from "
                    f"{self.assistant.name} in the last {cfg.alert_window_min:g} min.\n"
                    f"Latest: {phrase_for(obs['model_label'])} at {fmt_time(obs['ts'])} "
                    f"(model <code>{obs['model_label']}</code>, {obs['model_confidence']:.0%}).\n"
                    "This is a sound-based estimate, not a diagnosis. Send /audio to listen, /status for more.")
            self.db.add_notification(cfg.pet_id, "distress", text, [o["obs_id"] for o in recent])
        self.send(text)

    def _device_watch(self) -> None:
        """Alert when a device that sends heartbeats goes quiet. (Old firmware has no
        heartbeat and only uploads on sound, so silence from it is not an outage.)"""
        while True:
            time.sleep(60)
            try:
                for d in self.db.get_devices():
                    hb = d.get("last_heartbeat")
                    if not hb:
                        continue
                    kind = f"offline:{d['device_id']}"
                    offline = time.time() - hb > self.cfg.device_online_min * 60
                    last = self.db.last_notification(kind)
                    if offline and (not last or last["ts"] < hb):
                        t = f"⚠️ Sensor <code>{d['device_id']}</code> has been silent since {fmt_time(hb)}."
                        self.db.add_notification(self.cfg.pet_id, kind, t)
                        self.send(t)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
