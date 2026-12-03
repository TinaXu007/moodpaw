"""LifeTail conversational assistant: commands and plain-language questions.

Deterministic for now: a question is mapped to an intent by keyword rules,
the intent calls one read-only tool, and the answer is filled into a template
from the returned evidence. Nothing is invented — if there is no data, it says so.
"""
import re
import time
from dataclasses import dataclass
from datetime import datetime
from html import escape
from typing import Optional

from .labels import AFFECT_TEXT, phrase_for
from .tools import DAY, Tools, _day_start

DISCLAIMER = "<i>Estimates come from sound alone; they are not a diagnosis.</i>"


@dataclass
class Reply:
    text: str
    audio_path: Optional[str] = None
    audio_caption: Optional[str] = None


def fmt_time(ts: float) -> str:
    d = datetime.fromtimestamp(ts)
    if _day_start(ts) == _day_start(time.time()):
        return d.strftime("%-I:%M %p today")
    return d.strftime("%a %b %-d, %-I:%M %p")


def fmt_age(ts: float) -> str:
    s = max(0, time.time() - ts)
    if s < 90:
        return "just now"
    if s < 3600:
        return f"{int(s // 60)} min ago"
    if s < 2 * DAY:
        return f"{s / 3600:.1f} h ago"
    return f"{int(s // DAY)} days ago"


def bar(n: int, scale: float = 1.0, width: int = 12) -> str:
    return "▇" * min(width, int(round(n * scale)))


# Order matters: the first matching rule wins.
INTENT_RULES = [
    ("help",    r"^/?(help|start)\b|what can you do|commands"),
    ("device",  r"^/device|microphone|\bmic\b|sensor|device|connected|online|battery|jetson|server"),
    ("audio",   r"^/audio|recording|audio|listen|hear (her|him|it)|send (me )?(the )?(latest |last )?(clip|sound)|voice clip"),
    ("twin",    r"^/twin|twin|profile|personality|who is|voice changed|this month|characteristic"),
    ("compare", r"^/compare|compare|than usual|more vocal|less vocal|normal for|baseline|unusual"),
    ("yesterday", r"yesterday"),
    ("week",    r"^/(week|history)|week|history|past (few )?days|lately|recently"),
    ("emotion", r"^/emotion|emotion|mood|feel|upset|distress|angry|stress|pain|scared|happy"),
    ("memory",  r"^/memor|memor"),
    ("last",    r"^/last|last|latest|most recent|when did"),
    ("today",   r"^/today|today|cry|cried|meow|vocal|happened|while i was|this morning|tonight"),
    ("status",  r"^/status|how is|how's|hows|doing|okay|\bok\b|alright|status|check on"),
]


def detect_intent(text: str) -> str:
    t = text.strip().lower()
    t = re.sub(r"@\w+", "", t)  # "/status@MyBot" -> "/status"
    for intent, pattern in INTENT_RULES:
        if re.search(pattern, t):
            return intent
    return "unknown"


class Assistant:
    def __init__(self, tools: Tools):
        self.tools = tools
        self.cfg = tools.cfg
        self.pet = self.cfg.pet_id

    @property
    def name(self) -> str:
        return escape(self.cfg.pet_name)

    def handle(self, text: str) -> Reply:
        intent = detect_intent(text)
        fn = getattr(self, f"_{intent}", self._unknown)
        return fn()

    # ---------- shared pieces ----------
    def _device_line(self) -> str:
        devs = self.tools.get_device_status()["devices"]
        if not devs:
            return "🎙 Sensor: no device has connected yet."
        d = devs[0]
        if not d["last_contact"]:
            return f"🎙 Sensor <code>{escape(d['device_id'])}</code>: never heard from."
        if d["online"]:
            return f"🎙 Sensor: connected (last contact {fmt_age(d['last_contact'])})."
        return (f"⚠️ Sensor: no contact for {fmt_age(d['last_contact']).replace(' ago', '')}. "
                "Events during that time may be missing.")

    def _event_line(self, o: dict) -> str:
        conf = f"{o['model_confidence']:.0%}" if o.get("model_confidence") is not None else "n/a"
        return (f"• {fmt_time(o['ts'])} — {phrase_for(o.get('model_label'))} "
                f"(model: <code>{escape(o.get('model_label') or '?')}</code>, {conf}; "
                f"{AFFECT_TEXT.get(o['affect'], o['affect'])})")

    # ---------- intents ----------
    def _help(self) -> Reply:
        return Reply(
            f"🐾 <b>LifeTail AI</b> — I listen for {self.name}'s voice and remember it.\n\n"
            "/status — how is my cat right now\n"
            "/last — most recent vocal event\n"
            "/today — today's summary\n"
            "/emotion — recent emotional estimates\n"
            "/week — 7-day report  (/history)\n"
            "/compare — today vs. usual\n"
            "/audio — send the latest cat recording\n"
            "/memory — recent saved recordings\n"
            "/twin — digital-twin profile\n"
            "/device — sensor and server health\n\n"
            "You can also just ask, e.g. <i>“Did my cat cry today?”</i> or "
            "<i>“Is the microphone still connected?”</i>\n\n" + DISCLAIMER)

    def _status(self) -> Reply:
        st = self.tools.get_pet_status(self.pet)
        o = st["latest"]
        lines = [f"🐱 <b>{self.name} — status</b>"]
        if not o:
            lines.append("I have not recorded any cat vocalization yet.")
        else:
            lines.append(f"Latest vocal event: {phrase_for(o['model_label'])} at {fmt_time(o['ts'])} "
                         f"({fmt_age(o['ts'])}).")
            lines.append(f"Model estimate: <b>{AFFECT_TEXT[o['affect']]}</b> "
                         f"(<code>{escape(o['model_label'] or '?')}</code>, confidence {o['model_confidence']:.0%}).")
            lines.append(f"Past hour: {st['last_hour_count']} vocal event(s), "
                         f"{st['last_hour_distress']} possibly distress-associated.")
        lines.append(self._device_line())
        if not o or time.time() - o["ts"] > 1800:
            lines.append(f"Nothing recorded recently. Silence alone doesn't tell me whether {self.name} "
                         "is resting, sleeping, or just away from the microphone.")
        lines.append(DISCLAIMER)
        return Reply("\n".join(lines))

    def _last(self) -> Reply:
        ev = self.tools.get_recent_events(self.pet, 1)
        if not ev:
            return Reply(f"I have no recorded vocal events for {self.name} yet.\n{self._device_line()}")
        o = ev[0]
        return Reply(f"🕒 <b>Last vocal event</b> ({fmt_age(o['ts'])})\n{self._event_line(o)}\n"
                     f"Loudness peak {o.get('peak_dbfs')} dBFS. Source: {o.get('source')}.\n"
                     f"{self._device_line()}\nSend /audio to hear it.")

    def _day_report(self, day_ts: float, title: str) -> Reply:
        s = self.tools.get_daily_summary(self.pet, day_ts)
        lines = [f"📅 <b>{title} ({s['date']})</b>"]
        if not s["count"]:
            lines.append(f"No cat vocalizations recorded.")
        else:
            lines.append(f"{s['count']} vocal event(s), between {fmt_time(s['first'])} and {fmt_time(s['last'])}.")
            lines.append("Model labels: " + ", ".join(f"{escape(k)} ×{v}" for k, v in s["labels"].items()))
            lines.append("Estimates: " + ", ".join(f"{AFFECT_TEXT[k]} ×{v}" for k, v in s["affects"].items()))
            lines.append("By hour: " + ", ".join(f"{h}:00 ×{n}" for h, n in s["hours"].items()))
        rej = s["rejected"]
        if rej:
            lines.append(f"Filtered out: {rej.get('human_speech', 0)} clip(s) with human speech (audio deleted), "
                         f"{rej.get('silent', 0)} background-only clip(s).")
        lines.append(self._device_line())
        return Reply("\n".join(lines))

    def _today(self) -> Reply:
        return self._day_report(time.time(), "Today")

    def _yesterday(self) -> Reply:
        r = self._day_report(time.time() - DAY, "Yesterday")
        start = _day_start(time.time() - DAY)
        ev = self.tools.get_events_by_date(self.pet, start, start + DAY)[-5:]
        if ev:
            r.text += "\n\nLatest from that day:\n" + "\n".join(self._event_line(o) for o in ev)
        return r

    def _emotion(self) -> Reply:
        h = self.tools.get_emotion_history(self.pet, time.time() - DAY, time.time() + 1)
        lines = [f"💭 <b>Emotional estimates, last 24 h</b>"]
        if not h["count"]:
            lines.append("No vocalizations in the last 24 h, so no estimate is possible.")
        else:
            for k, v in sorted(h["affects"].items(), key=lambda kv: -kv[1]):
                lines.append(f"{AFFECT_TEXT[k]}: {v}")
            lines.append("\nMost recent:")
            lines += [self._event_line(o) for o in reversed(h["recent"])]
        lines.append(DISCLAIMER)
        return Reply("\n".join(lines))

    def _week(self) -> Reply:
        w = self.tools.get_weekly_summary(self.pet)
        mx = max([d["count"] for d in w["days"]] + [1])
        lines = ["📊 <b>Last 7 days</b>  (vocal events / possibly distress-associated)"]
        for d in w["days"]:
            note = "" if d["device_heard"] else "  — no data (sensor silent/offline)"
            lines.append(f"<code>{d['date']}</code> {bar(d['count'], 12 / mx)} {d['count']}/{d['distress']}{note}")
        if w["count"]:
            lines.append("Top labels: " + ", ".join(f"{escape(k)} ×{v}" for k, v in list(w["labels"].items())[:4]))
        total = self.tools.get_digital_twin(self.pet)
        if total["observations"] > w["count"]:
            lines.append(f"All-time memory: {total['observations']} vocal events over {total['days_observed']} day(s), "
                         f"since {fmt_time(total['first_seen'])}. See /twin.")
        return Reply("\n".join(lines))

    def _compare(self) -> Reply:
        c = self.tools.compare_behavior(self.pet)
        lines = ["⚖️ <b>Today vs. usual</b>"]
        if not c["baseline_days"]:
            lines.append("I don't have earlier days to compare with yet — the baseline builds as I listen.")
            lines.append(f"Today so far: {c['today_count']} vocal event(s).")
            return Reply("\n".join(lines))
        base = c["baseline_per_day"]
        lines.append(f"Today so far: <b>{c['today_count']}</b> vocal events "
                     f"({c['today_distress']} possibly distress-associated).")
        lines.append(f"Personal baseline: <b>{base:.1f}</b>/day ({c['baseline_distress_per_day']:.1f} distress-associated), "
                     f"from {c['baseline_days']} day(s) with data since {fmt_time(c['baseline_from'])}.")
        if c["today_count"] > base * 1.5 and c["today_count"] - base >= 3:
            lines.append(f"→ {self.name} has been <b>more vocal than usual</b> today.")
        elif c["today_count"] < base * 0.5:
            lines.append(f"→ Fewer vocal events than usual so far — the day may not be over, "
                         "or the sensor may have been off.")
        else:
            lines.append("→ Within the usual range.")
        lines.append(f"<i>Baseline counts only days on which the sensor sent data; {c['baseline_days']} day(s) "
                     "is a small sample.</i>")
        return Reply("\n".join(lines))

    def _audio(self) -> Reply:
        o = self.tools.get_latest_audio(self.pet)
        if not o:
            return Reply("No eligible cat recording is stored yet. (Clips with human speech are never kept.)")
        return Reply(f"🔊 Sending the latest cat recording from {fmt_time(o['ts'])} ({fmt_age(o['ts'])}).",
                     audio_path=o["audio_path"],
                     audio_caption=f"{fmt_time(o['ts'])} · model: {o['model_label']} "
                                   f"{o['model_confidence']:.0%} · {AFFECT_TEXT[o['affect']]}")

    def _memory(self) -> Reply:
        ev = [o for o in self.tools.get_recent_events(self.pet, 50) if o.get("audio_path")][:5]
        if not ev:
            return Reply("No audio memories yet.")
        return Reply("🗂 <b>Recent audio memories</b>\n" + "\n".join(self._event_line(o) for o in ev) +
                     "\n\nSend /audio to play the latest one.")

    def _twin(self) -> Reply:
        t = self.tools.get_digital_twin(self.pet)
        if not t["observations"]:
            return Reply(f"🧬 {self.name}'s digital twin is empty — it starts building with the first recorded meow.")
        lines = [f"🧬 <b>{escape(t['name'] or 'Cat')} — digital twin</b>",
                 f"Listening since {fmt_time(t['first_seen'])}: {t['observations']} vocal events "
                 f"over {t['days_observed']} day(s).",
                 "Most active hours: " + ", ".join(f"{h}:00 ({n})" for h, n in t["top_hours"]),
                 "Vocal repertoire (model labels): " + ", ".join(
                     f"{escape(k)} {v / t['observations']:.0%}" for k, v in list(t["label_distribution"].items())[:5]),
                 "Estimated affect: " + ", ".join(
                     f"{AFFECT_TEXT[k]} {v / t['observations']:.0%}" for k, v in t["affect_distribution"].items()),
                 f"Typical loudness peak: {t['avg_peak_dbfs']} dBFS · clip length {t['avg_clip_s']} s",
                 f"Audio memories stored: {t['saved_audio']}",
                 f"Last heard: {fmt_time(t['last_seen'])} ({fmt_age(t['last_seen'])})",
                 "<i>The twin is a statistical profile from recorded sounds; it grows with every new recording.</i>"]
        return Reply("\n".join(lines))

    def _device(self) -> Reply:
        st = self.tools.get_device_status()
        lines = ["🛠 <b>System status</b>", self._device_line()]
        for d in st["devices"]:
            hb = fmt_age(d["last_heartbeat"]) if d.get("last_heartbeat") else "no heartbeat (old firmware)"
            up = fmt_age(d["last_upload"]) if d.get("last_upload") else "never"
            lines.append(f"• <code>{escape(d['device_id'])}</code>: last upload {up}; heartbeat {hb}"
                         + (f"; Wi-Fi {d['rssi']} dBm" if d.get("rssi") is not None else "")
                         + (f"; firmware {escape(d['firmware'])}" if d.get("firmware") else "")
                         + (f"; {d['pending_uploads']} pending" if d.get("pending_uploads") else ""))
        s = st["server"]
        lines.append(f"🖥 Server up {s['uptime_s'] // 3600}h{(s['uptime_s'] % 3600) // 60:02d}m · "
                     f"model {'ready' if s['model_ready'] else 'NOT loaded'} · queue {s['queue']} · "
                     f"disk free {s['disk_free_gb']} GB · load {s['load']}"
                     + (f" · {s['temp_c']} °C" if s.get("temp_c") is not None else ""))
        return Reply("\n".join(lines))

    def _unknown(self) -> Reply:
        return Reply("I'm not sure what you're asking. I can answer about status, today, the last event, "
                     "this week, emotions, recordings, the digital twin, or the sensor. Try /help.")
