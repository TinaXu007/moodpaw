"""Unit + integration tests that run without the heavy models (stub analyzer).

    pet-vocal-emotion/venv/bin/python -m unittest discover -s tests -v
"""
import io
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lifetail.assistant import Assistant, detect_intent  # noqa: E402
from lifetail.audio import analyze_activity, decode_upload  # noqa: E402
from lifetail.bot import TelegramBot  # noqa: E402
from lifetail.config import Config  # noqa: E402
from lifetail.db import Database  # noqa: E402
from lifetail.tools import Tools  # noqa: E402
from lifetail.worker import InferenceWorker, Pipeline  # noqa: E402

SR = 16000


def tone(seconds=3.0, amp=0.3, dc=0.04, burst=True):
    t = np.arange(int(SR * seconds)) / SR
    x = np.full_like(t, dc) + np.random.randn(len(t)) * 0.002
    if burst:
        s = slice(int(SR * 1.0), int(SR * 1.6))
        x[s] += amp * np.sin(2 * np.pi * 700 * t[s])
    return x.astype(np.float32)


def wav_bytes(x):
    buf = io.BytesIO()
    sf.write(buf, x, SR, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class StubAnalyzer:
    def __init__(self, label="Fighting", conf=0.95):
        self.label, self.conf = label, conf

    def analyze_file(self, path, species="cat"):
        return {"cat_emotion": {"label": self.label, "confidence": self.conf, "per_class": {self.label: self.conf}},
                "arousal": 0.4}


class StubSpeech:
    def __init__(self, p=0.0):
        self.p = p

    def speech_probability(self, audio, sr):
        return self.p


def make_env(tmp):
    os.environ["LIFETAIL_DATA_DIR"] = tmp
    os.environ["LIFETAIL_TELEGRAM"] = "0"
    os.environ["PET_NAME"] = "Mochi"
    cfg = Config()
    cfg.ensure_dirs()
    db = Database(cfg.db_path)
    db.ensure_pet(cfg.pet_id, cfg.pet_name, cfg.species)
    return cfg, db


class AudioTests(unittest.TestCase):
    def test_dc_offset_only_is_not_activity(self):
        self.assertFalse(analyze_activity(tone(burst=False), SR).active)

    def test_burst_is_activity(self):
        self.assertTrue(analyze_activity(tone(), SR).active)

    def test_decode_wav_and_raw_pcm(self):
        x = tone()
        a, sr = decode_upload(wav_bytes(x))
        self.assertEqual(sr, SR)
        self.assertEqual(len(a), len(x))
        raw = (x * 32767).astype(np.int16).tobytes()
        b, sr2 = decode_upload(raw, 16000, 16, 1)
        self.assertEqual(len(b), len(x))


class IntentTests(unittest.TestCase):
    CASES = {
        "How is my cat doing right now?": "status",
        "Did my cat cry today?": "today",
        "Has my cat been more vocal than usual?": "compare",
        "What happened while I was at school?": "today",
        "When did my cat last meow?": "last",
        "Show me yesterday's memories.": "yesterday",
        "Send me the latest recording.": "audio",
        "Compare today's behavior with last week.": "compare",
        "How has my cat's voice changed this month?": "twin",
        "Is the microphone still connected?": "device",
        "/status": "status", "/today": "today", "/last": "last", "/emotion": "emotion",
        "/week": "week", "/history": "week", "/compare": "compare", "/audio": "audio",
        "/memory": "memory", "/twin": "twin", "/device": "device", "/help": "help", "/start": "help",
        "/status@LifeTailBot": "status",
    }

    def test_spec_questions(self):
        for q, want in self.CASES.items():
            with self.subTest(q=q):
                self.assertEqual(detect_intent(q), want)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg, self.db = make_env(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _rec(self, rid, x, ts=None, source="live"):
        p = self.cfg.audio_dir / f"{rid}.wav"
        sf.write(str(p), x, SR)
        self.db.add_recording(recording_id=rid, device_id="xiao", pet_id=self.cfg.pet_id, ts=ts or time.time(),
                              duration_s=len(x) / SR, sample_rate=SR, audio_path=str(p), source=source)
        return self.db.get_recording(rid), p

    def test_cat_sound_becomes_observation(self):
        pipe = Pipeline(self.cfg, self.db, StubAnalyzer("Fighting", 0.97), StubSpeech(0.0))
        rec, p = self._rec("r1", tone())
        obs = pipe.process(rec)
        self.assertEqual(obs["kind"], "pet_vocal")
        self.assertEqual(obs["affect"], "possible_distress")
        self.assertTrue(p.exists())
        self.assertEqual(self.db.get_recording("r1")["status"], "done")

    def test_low_confidence_is_unknown(self):
        pipe = Pipeline(self.cfg, self.db, StubAnalyzer("Happy", 0.4), StubSpeech(0.0))
        obs = pipe.process(self._rec("r2", tone())[0])
        self.assertEqual(obs["affect"], "unknown")

    def test_human_speech_audio_is_deleted(self):
        pipe = Pipeline(self.cfg, self.db, StubAnalyzer(), StubSpeech(0.9))
        rec, p = self._rec("r3", tone())
        obs = pipe.process(rec)
        self.assertEqual(obs["kind"], "human_speech")
        self.assertFalse(p.exists())
        self.assertIsNone(self.db.get_recording("r3")["audio_path"])

    def test_dc_only_clip_is_silent_not_classified(self):
        pipe = Pipeline(self.cfg, self.db, StubAnalyzer(), StubSpeech(0.0))
        obs = pipe.process(self._rec("r4", tone(burst=False))[0])
        self.assertEqual(obs["kind"], "silent")
        self.assertIsNone(obs.get("model_label"))

    def test_duplicate_recording_rejected(self):
        self._rec("dup", tone())
        self.assertFalse(self.db.add_recording(recording_id="dup", device_id="x", pet_id="cat_001", ts=1.0,
                                               audio_path="x", source="live"))

    def test_queued_recordings_resume_after_restart(self):
        self._rec("pending", tone())
        w = InferenceWorker(Pipeline(self.cfg, self.db, StubAnalyzer(), StubSpeech()))
        w.start()
        deadline = time.time() + 5
        while time.time() < deadline and self.db.get_recording("pending")["status"] == "queued":
            time.sleep(0.05)
        self.assertEqual(self.db.get_recording("pending")["status"], "done")

    def test_alert_needs_repeats_and_respects_cooldown(self):
        pipe = Pipeline(self.cfg, self.db, StubAnalyzer("Fighting", 0.97), StubSpeech())
        bot = TelegramBot(self.cfg, self.db, Assistant(Tools(self.cfg, self.db)))
        sent = []
        bot.send = lambda text, chat_id=None: sent.append(text) or True
        bot.on_observation(pipe.process(self._rec("a1", tone())[0]))
        self.assertEqual(len(sent), 0, "a single detection must not alert")
        bot.on_observation(pipe.process(self._rec("a2", tone())[0]))
        self.assertEqual(len(sent), 1)
        bot.on_observation(pipe.process(self._rec("a3", tone())[0]))
        self.assertEqual(len(sent), 1, "cooldown must suppress duplicates")

    def test_imported_history_never_alerts(self):
        pipe = Pipeline(self.cfg, self.db, StubAnalyzer("Fighting", 0.97), StubSpeech())
        bot = TelegramBot(self.cfg, self.db, Assistant(Tools(self.cfg, self.db)))
        sent = []
        bot.send = lambda text, chat_id=None: sent.append(text) or True
        for i in range(3):
            bot.on_observation(pipe.process(self._rec(f"i{i}", tone(), source="import")[0]))
        self.assertEqual(sent, [])


class AuthTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["TELEGRAM_ALLOWED_USER_IDS"] = "111"
        self.cfg, self.db = make_env(self.tmp.name)
        self.bot = TelegramBot(self.cfg, self.db, Assistant(Tools(self.cfg, self.db)))
        self.sent = []
        self.bot.send = lambda text, chat_id=None: self.sent.append((chat_id, text)) or True

    def tearDown(self):
        os.environ.pop("TELEGRAM_ALLOWED_USER_IDS", None)
        self.tmp.cleanup()

    def test_unauthorized_user_gets_nothing(self):
        self.bot.handle_message({"chat": {"id": 999, "type": "private"}, "from": {"id": 999}, "text": "/status"})
        self.assertEqual(self.sent, [])

    def test_allowlisted_user_gets_answer(self):
        self.bot.handle_message({"chat": {"id": 111, "type": "private"}, "from": {"id": 111}, "text": "/status"})
        self.assertEqual(len(self.sent), 1)

    def test_allowlisted_user_in_unlisted_group_is_ignored(self):
        self.bot.handle_message({"chat": {"id": -5, "type": "group"}, "from": {"id": 111}, "text": "/status"})
        self.assertEqual(self.sent, [])


class AssistantTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg, self.db = make_env(self.tmp.name)
        self.a = Assistant(Tools(self.cfg, self.db))

    def tearDown(self):
        self.tmp.cleanup()

    def test_empty_memory_is_honest(self):
        r = self.a.handle("How is my cat doing?")
        self.assertIn("not recorded any", r.text)
        self.assertIn("Silence alone", r.text)
        self.assertIn("no device has connected", r.text)

    def test_every_intent_renders_with_data(self):
        pipe = Pipeline(self.cfg, self.db, StubAnalyzer("Fighting", 0.97), StubSpeech())
        self.db.touch_device("xiao", self.cfg.pet_id, upload=True)
        for i, ts in enumerate([time.time() - 3 * 86400, time.time() - 86400, time.time() - 60]):
            p = self.cfg.audio_dir / f"h{i}.wav"
            sf.write(str(p), tone(), SR)
            self.db.add_recording(recording_id=f"h{i}", device_id="xiao", pet_id=self.cfg.pet_id, ts=ts,
                                  duration_s=3, sample_rate=SR, audio_path=str(p), source="import")
            pipe.process(self.db.get_recording(f"h{i}"))
        for cmd in ["/help", "/status", "/last", "/today", "yesterday", "/emotion", "/week", "/compare",
                    "/audio", "/memory", "/twin", "/device", "blah"]:
            with self.subTest(cmd=cmd):
                r = self.a.handle(cmd)
                self.assertTrue(r.text)
        self.assertIsNotNone(self.a.handle("/audio").audio_path)
        self.assertIn("Mochi", self.a.handle("/twin").text)
        self.assertIn("Personal baseline", self.a.handle("/compare").text)


class ServerTests(unittest.TestCase):
    """HTTP endpoints through Flask's test client (no models, stub pipeline)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["LIFETAIL_DEVICE_TOKEN"] = "secret"
        self.cfg, self.db = make_env(self.tmp.name)
        import server
        self.worker = InferenceWorker(Pipeline(self.cfg, self.db, StubAnalyzer(), StubSpeech()))
        self.worker.start()
        self.app = server.create_app(self.cfg, self.db, self.worker, Tools(self.cfg, self.db, self.worker)).test_client()

    def tearDown(self):
        os.environ.pop("LIFETAIL_DEVICE_TOKEN", None)
        self.tmp.cleanup()

    def _up(self, rid, token="secret"):
        return self.app.post("/api/v1/audio/upload?wait=1", data=wav_bytes(tone()),
                             headers={"X-Device-Id": "xiao_1", "X-Recording-Id": rid, "X-Device-Token": token,
                                      "X-Timestamp": str(time.time())})

    def test_upload_processed_and_duplicate_detected(self):
        r = self._up("abc")
        self.assertEqual(r.status_code, 202)
        self.assertEqual(r.get_json()["observation"]["kind"], "pet_vocal")
        r2 = self._up("abc")
        self.assertTrue(r2.get_json()["duplicate"])

    def test_bad_token_rejected(self):
        self.assertEqual(self._up("x", token="nope").status_code, 401)

    def test_legacy_wav_upload(self):
        r = self.app.post("/upload_audio?wait=1", data=wav_bytes(tone()), headers={"Content-Type": "audio/wav"})
        self.assertEqual(r.status_code, 202)
        self.assertEqual(r.get_json()["observation"]["kind"], "pet_vocal")

    def test_heartbeat_and_status(self):
        r = self.app.post("/api/v1/devices/heartbeat", json={"device_id": "xiao_1", "rssi": -60},
                          headers={"X-Device-Token": "secret"})
        self.assertEqual(r.status_code, 200)
        st = self.app.get(f"/api/v1/pets/{self.cfg.pet_id}/status").get_json()
        self.assertTrue(st["device"]["devices"][0]["online"])
        self.assertEqual(self.app.get("/api/v1/pets/other/status").status_code, 404)
        self.assertEqual(self.app.get("/events.html").status_code, 200)


if __name__ == "__main__":
    unittest.main()
