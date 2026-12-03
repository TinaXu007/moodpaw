"""LifeTail AI server (evolved from the MoodPaw Flask server).

XIAO mic -> HTTP upload -> queue -> [activity gate -> human-speech filter -> cat model]
-> SQLite memory -> Telegram assistant.

Run:
    source pet-vocal-emotion/venv/bin/activate
    python server.py                 # 0.0.0.0:8000
    python server.py --no-telegram   # local testing without the bot

Endpoints:
    GET  /ping, /health, /events.html (live table)
    POST /upload_audio, /analyze           legacy MoodPaw firmware (WAV or raw PCM body)
    POST /api/v1/audio/upload              new firmware (X-Device-Id, X-Recording-Id, X-Timestamp, token)
    POST /api/v1/devices/heartbeat
    GET  /api/v1/pets, /api/v1/pets/<id>/{status,events,summary,profile,memories}
"""
import argparse
import os
import sys
import time
import uuid
from datetime import datetime
from html import escape
from pathlib import Path

from flask import Flask, jsonify, request

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE / "pet-vocal-emotion"))
sys.path.insert(0, str(_HERE))

from pet_emotion.notify import load_env_file  # noqa: E402

for _candidate in (_HERE / "telegram.env", _HERE / ".env", _HERE / "pet-vocal-emotion" / ".env"):
    if load_env_file(str(_candidate)):
        print(f"loaded env from {_candidate}")
        break

from lifetail.assistant import Assistant  # noqa: E402
from lifetail.audio import AudioError, decode_upload, write_wav  # noqa: E402
from lifetail.bot import TelegramBot  # noqa: E402
from lifetail.config import Config  # noqa: E402
from lifetail.db import Database  # noqa: E402
from lifetail.tools import Tools  # noqa: E402
from lifetail.worker import InferenceWorker, Pipeline  # noqa: E402


def parse_ts(value) -> float:
    if not value:
        return time.time()
    try:
        v = float(value)
        return v / 1000 if v > 1e11 else v  # accept ms
    except ValueError:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()


def create_app(cfg: Config, db: Database, worker: InferenceWorker, tools: Tools) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = cfg.max_upload_bytes

    def accept_upload(raw: bytes, device_id: str, recording_id: str, ts: float, source: str,
                      sr_hdr: int, bits: int, ch: int, firmware=None):
        if db.recording_exists(recording_id):
            return {"accepted": True, "duplicate": True, "recording_id": recording_id}, 200
        try:
            audio, sr = decode_upload(raw, sr_hdr, bits, ch)
        except AudioError as e:
            return {"accepted": False, "error": str(e)}, 400
        dur = len(audio) / sr
        if dur < 0.2 or dur > cfg.max_duration_s:
            return {"accepted": False, "error": f"duration {dur:.1f}s out of range"}, 400
        path = cfg.audio_dir / f"{recording_id}.wav"
        write_wav(path, audio, sr)
        db.touch_device(device_id, cfg.pet_id, upload=True, ip=request.remote_addr, firmware=firmware)
        if not db.add_recording(recording_id=recording_id, device_id=device_id, pet_id=cfg.pet_id, ts=ts,
                                duration_s=round(dur, 2), sample_rate=sr, audio_path=str(path), source=source):
            return {"accepted": True, "duplicate": True, "recording_id": recording_id}, 200
        queued = worker.submit(recording_id)
        print(f"[upload] {device_id} {recording_id} {dur:.1f}s @ {sr} Hz queued={queued}", flush=True)
        return {"accepted": True, "duplicate": False, "recording_id": recording_id, "queued": queued}, 202

    def maybe_wait(resp: dict) -> dict:
        """?wait=1 blocks until inference finishes (handy for tests and the replay script)."""
        if request.args.get("wait") != "1" or not resp.get("accepted"):
            return resp
        deadline = time.time() + 60
        while time.time() < deadline:
            with db.connect() as c:
                r = c.execute("SELECT * FROM observations WHERE recording_id=?", (resp["recording_id"],)).fetchone()
            if r:
                o = dict(r)
                o.pop("per_class", None)
                resp["observation"] = o
                break
            time.sleep(0.2)
        return resp

    def device_auth_ok() -> bool:
        return not cfg.device_token or request.headers.get("X-Device-Token") == cfg.device_token

    @app.get("/ping")
    def ping():
        return jsonify({"status": "ok"})

    @app.get("/health")
    def health():
        return jsonify(tools.get_device_status())

    @app.post("/upload_audio")
    @app.post("/analyze")
    def legacy_upload():
        if not cfg.allow_legacy_upload:
            return jsonify({"accepted": False, "error": "legacy upload disabled"}), 403
        h = request.headers
        resp, code = accept_upload(
            request.get_data(), h.get("X-Device", "xiao_legacy"), f"rec_{uuid.uuid4().hex[:12]}",
            time.time(), "live", int(h.get("X-Sample-Rate", 16000)), int(h.get("X-Bits-Per-Sample", 16)),
            int(h.get("X-Channels", 1)))
        return jsonify(maybe_wait(resp)), code

    @app.post("/api/v1/audio/upload")
    def upload_v1():
        if not device_auth_ok():
            return jsonify({"accepted": False, "error": "unauthorized device"}), 401
        h = request.headers
        device_id = h.get("X-Device-Id") or request.form.get("device_id")
        recording_id = h.get("X-Recording-Id") or request.form.get("recording_id")
        if not device_id or not recording_id:
            return jsonify({"accepted": False, "error": "X-Device-Id and X-Recording-Id are required"}), 400
        raw = request.files["audio"].read() if "audio" in request.files else request.get_data()
        source = h.get("X-Source", "live") if h.get("X-Source") in ("live", "replay") else "live"
        resp, code = accept_upload(
            raw, device_id, recording_id, parse_ts(h.get("X-Timestamp")), source,
            int(h.get("X-Sample-Rate", 16000)), int(h.get("X-Bits-Per-Sample", 16)), int(h.get("X-Channels", 1)),
            firmware=h.get("X-Firmware"))
        return jsonify(maybe_wait(resp)), code

    @app.post("/api/v1/devices/heartbeat")
    def heartbeat():
        if not device_auth_ok():
            return jsonify({"ok": False, "error": "unauthorized device"}), 401
        j = request.get_json(silent=True) or {}
        device_id = j.get("device_id") or request.headers.get("X-Device-Id")
        if not device_id:
            return jsonify({"ok": False, "error": "device_id required"}), 400
        db.touch_device(device_id, cfg.pet_id, heartbeat=True, ip=request.remote_addr,
                        firmware=j.get("firmware"), rssi=j.get("rssi"), pending=j.get("pending_uploads"))
        return jsonify({"ok": True, "server_time": time.time()})

    def _pet_or_404(pet_id):
        return pet_id == cfg.pet_id

    @app.get("/api/v1/pets")
    def pets():
        return jsonify(db.list_pets())

    @app.get("/api/v1/pets/<pet_id>/status")
    def pet_status(pet_id):
        if not _pet_or_404(pet_id):
            return jsonify({"error": "unknown pet"}), 404
        return jsonify(tools.get_pet_status(pet_id))

    @app.get("/api/v1/pets/<pet_id>/events")
    def pet_events(pet_id):
        if not _pet_or_404(pet_id):
            return jsonify({"error": "unknown pet"}), 404
        limit = min(int(request.args.get("limit", 50)), 500)
        return jsonify(tools.get_recent_events(pet_id, limit))

    @app.get("/api/v1/pets/<pet_id>/summary")
    def pet_summary(pet_id):
        if not _pet_or_404(pet_id):
            return jsonify({"error": "unknown pet"}), 404
        return jsonify({"today": tools.get_daily_summary(pet_id), "week": tools.get_weekly_summary(pet_id),
                        "compare": tools.compare_behavior(pet_id)})

    @app.get("/api/v1/pets/<pet_id>/profile")
    def pet_profile(pet_id):
        if not _pet_or_404(pet_id):
            return jsonify({"error": "unknown pet"}), 404
        return jsonify(tools.get_digital_twin(pet_id))

    @app.get("/api/v1/pets/<pet_id>/memories")
    def pet_memories(pet_id):
        if not _pet_or_404(pet_id):
            return jsonify({"error": "unknown pet"}), 404
        return jsonify([o for o in tools.get_recent_events(pet_id, 200) if o.get("audio_path")][:50])

    @app.get("/events.html")
    def events_html():
        rows = db.observations(cfg.pet_id, kinds=None, limit=40)
        color = {"possible_distress": "#ffd9d9", "calm": "#dcf5dc", "other": "#eef", "unknown": "#f4f4f4"}
        def cell(v):
            return "" if v is None else escape(str(v))

        trs = "".join(
            f"<tr style='background:{color.get(o['affect'], '#fff')}'>"
            f"<td>{datetime.fromtimestamp(o['ts']):%m-%d %H:%M:%S}</td><td>{cell(o.get('device_id'))}</td>"
            f"<td>{o['kind']}</td><td>{cell(o.get('model_label'))}</td><td>{cell(o.get('model_confidence'))}</td>"
            f"<td>{o['affect']}</td><td>{cell(o.get('peak_dbfs'))}</td><td>{cell(o.get('speech_prob'))}</td>"
            f"<td>{cell(o.get('source'))}</td></tr>" for o in rows)
        return (f"<html><head><meta http-equiv='refresh' content='3'><title>LifeTail live</title>"
                "<style>body{font-family:-apple-system,sans-serif;margin:24px}td,th{padding:4px 10px;"
                "text-align:left;font-size:14px}</style></head><body>"
                f"<h2>LifeTail AI — live observations ({escape(cfg.pet_name)})</h2>"
                "<table><tr><th>time</th><th>device</th><th>kind</th><th>model label</th><th>conf</th>"
                f"<th>estimate</th><th>peak dBFS</th><th>speech</th><th>source</th></tr>{trs}</table></body></html>")

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-telegram", action="store_true")
    args = ap.parse_args()
    if args.no_telegram:
        os.environ["LIFETAIL_TELEGRAM"] = "0"

    cfg = Config()
    cfg.ensure_dirs()
    db = Database(cfg.db_path)
    db.ensure_pet(cfg.pet_id, cfg.pet_name, cfg.species)

    print("loading PetAnalyzer (emotion2vec + cat M5)...", flush=True)
    from pet_emotion.human_filter import HumanSpeechFilter
    from pet_emotion.pipeline import PetAnalyzer
    analyzer = PetAnalyzer(weights_dir=str(_HERE / "pet-vocal-emotion" / "weights"))
    print("loading Silero VAD (human-speech filter)...", flush=True)
    speech = HumanSpeechFilter()
    speech._ensure_loaded()

    started = time.time()
    pipeline = Pipeline(cfg, db, analyzer, speech)
    worker = InferenceWorker(pipeline)
    tools = Tools(cfg, db, worker, started_at=started, model_ready=True)
    assistant = Assistant(tools)
    bot = TelegramBot(cfg, db, assistant)
    worker.on_observation = bot.on_observation
    worker.start()
    bot.start()
    if bot.enabled:
        bot.send(f"🐾 LifeTail AI is online and listening for {assistant.name}. Send /help.")

    app = create_app(cfg, db, worker, tools)
    print(f"ready on 0.0.0.0:{args.port}  (db: {cfg.db_path})", flush=True)
    app.run(host="0.0.0.0", port=args.port, debug=False, use_reloader=False, threaded=True)


if __name__ == "__main__":
    main()
