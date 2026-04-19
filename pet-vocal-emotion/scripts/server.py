"""Minimal Flask server that receives WAV uploads from the XIAO and runs PetAnalyzer.

Start:
    pip install flask
    python scripts/server.py              # listens on 0.0.0.0:8000
    python scripts/server.py --port 8080 --species dog

Endpoints:
    POST /analyze?species=dog|cat   -> body: audio/wav bytes  -> JSON verdict
    GET  /                          -> last N events as JSON (for a quick peek)
    GET  /events.html               -> same but as an auto-refreshing HTML table

The XIAO firmware at firmware/xiao_wifi_stream/ uploads here.
"""
import argparse
import datetime as dt
import os
import sys
import tempfile
import threading
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from flask import Flask, jsonify, request, Response
except ImportError:
    sys.exit("flask missing. pip install flask")

from pet_emotion import PetAnalyzer, HumanSpeechFilter
from pet_emotion.notify import TelegramNotifier, load_env_file

MAX_EVENTS = 100
EVENTS: "deque[dict]" = deque(maxlen=MAX_EVENTS)
EVENTS_LOCK = threading.Lock()
ANALYZER: "PetAnalyzer | None" = None
NOTIFIER: "TelegramNotifier | None" = None
HUMAN_FILTER: "HumanSpeechFilter | None" = None
HUMAN_THRESHOLD = 0.5
DEFAULT_SPECIES = "dog"


def load_env_files() -> None:
    """Look for .env in a few reasonable places without being clever."""
    here = Path(__file__).resolve()
    candidates = [
        here.parents[1] / ".env",
        here.parents[2] / "telegram.env",
        here.parents[2] / ".env",
        Path.cwd() / ".env",
        Path.cwd() / "telegram.env",
    ]
    for p in candidates:
        if load_env_file(str(p)):
            print(f"loaded env from {p}", flush=True)
            break


def build_app(species_default: str) -> Flask:
    app = Flask(__name__)

    @app.route("/analyze", methods=["POST"])
    def analyze():
        body = request.get_data()
        if not body:
            return jsonify({"error": "empty body"}), 400

        species = (request.args.get("species") or species_default).lower()
        if species not in ("dog", "cat"):
            return jsonify({"error": f"unknown species '{species}'"}), 400

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(body)
            tmp_path = tmp.name

        now_iso = dt.datetime.now().isoformat(timespec="seconds")
        base_event = {
            "time": now_iso,
            "client": request.remote_addr,
            "species": species,
            "bytes": len(body),
        }

        try:
            if HUMAN_FILTER is not None:
                import soundfile as sf
                audio_arr, sr = sf.read(tmp_path, always_2d=True)
                mono = audio_arr.mean(axis=1)
                speech_prob = HUMAN_FILTER.speech_probability(mono, sr)
                if speech_prob >= HUMAN_THRESHOLD:
                    event = {
                        **base_event,
                        "verdict": "HUMAN_SPEECH",
                        "verdict_detail": f"rejected, speech_prob={speech_prob:.2f}",
                        "arousal": 0.0,
                        "speech_prob": round(float(speech_prob), 3),
                        "specific": None,
                        "specific_label": None,
                    }
                    with EVENTS_LOCK:
                        EVENTS.append(event)
                    print(f"[{now_iso}] {event['client']:15s}  {species:3s}  "
                          f"HUMAN_SPEECH rejected (p={speech_prob:.2f})", flush=True)
                    return jsonify({"verdict": "HUMAN_SPEECH", "speech_prob": speech_prob})

            result = ANALYZER.analyze_file(tmp_path, species=species)
        except Exception as e:
            return jsonify({"error": f"{type(e).__name__}: {e}"}), 500
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        event = {
            **base_event,
            "verdict": result.get("verdict"),
            "verdict_detail": result.get("verdict_detail"),
            "arousal": round(float(result.get("arousal", 0.0)), 3),
            "specific": None,
            "specific_label": None,
        }
        if "dog_sound" in result:
            d = result["dog_sound"]
            event["specific"] = f"{d['label']} ({d['confidence']:.2f})"
            event["specific_label"] = d["label"].replace("dog_", "")
        if "cat_emotion" in result:
            c = result["cat_emotion"]
            event["specific"] = f"{c['label']} ({c['confidence']:.2f})"
            event["specific_label"] = c["label"]

        with EVENTS_LOCK:
            EVENTS.append(event)

        print(f"[{event['time']}] {event['client']:15s}  "
              f"{event['species']:3s}  {event['verdict']:8s}  "
              f"{event.get('verdict_detail') or '':20s}  "
              f"spec={event.get('specific','')}", flush=True)

        if NOTIFIER is not None:
            NOTIFIER.maybe_notify(event)

        return jsonify({
            "verdict": event["verdict"],
            "detail": event["verdict_detail"],
            "arousal": event["arousal"],
            "specific": event.get("specific", ""),
        })

    @app.route("/", methods=["GET"])
    def list_events():
        with EVENTS_LOCK:
            return jsonify(list(EVENTS)[-50:])

    @app.route("/events.html", methods=["GET"])
    def events_html():
        with EVENTS_LOCK:
            rows = list(EVENTS)[-50:][::-1]
        body = "\n".join(
            f"<tr><td>{e['time']}</td><td>{e['client']}</td><td>{e['species']}</td>"
            f"<td><b>{e['verdict']}</b></td><td>{e.get('verdict_detail','')}</td>"
            f"<td>{e.get('specific','')}</td><td>{e.get('arousal','')}</td></tr>"
            for e in rows
        )
        html = f"""<!doctype html><html><head>
<meta http-equiv="refresh" content="3">
<title>pet-vocal-emotion events</title>
<style>
body{{font-family:system-ui;margin:24px}}
table{{border-collapse:collapse}}
td,th{{padding:4px 10px;border-bottom:1px solid #eee;text-align:left}}
.WARNING{{background:#ffe4e4}} .AGITATED{{background:#fff4d6}} .DISTRESS{{background:#ffe4e4}}
</style></head><body>
<h2>recent events ({len(rows)}/{MAX_EVENTS})</h2>
<table><thead><tr><th>time</th><th>client</th><th>species</th><th>verdict</th><th>detail</th><th>specific</th><th>arousal</th></tr></thead>
<tbody>{body}</tbody></table></body></html>"""
        return Response(html, mimetype="text/html")

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--species", choices=["dog", "cat"], default=DEFAULT_SPECIES,
                    help="default species for POSTs that don't pass ?species=...")
    ap.add_argument("--weights-dir", default=None)
    ap.add_argument("--no-telegram", action="store_true",
                    help="run without telegram even if TELEGRAM_BOT_TOKEN is set")
    ap.add_argument("--no-human-filter", action="store_true",
                    help="skip the Silero VAD human speech filter")
    ap.add_argument("--human-threshold", type=float, default=0.5,
                    help="speech-prob threshold for rejecting a clip as human (default 0.5)")
    args = ap.parse_args()

    load_env_files()

    weights_dir = args.weights_dir or str(Path(__file__).resolve().parents[1] / "weights")

    print("loading PetAnalyzer...", flush=True)
    global ANALYZER, NOTIFIER, HUMAN_FILTER, HUMAN_THRESHOLD
    ANALYZER = PetAnalyzer(weights_dir=weights_dir)

    if not args.no_human_filter:
        print("loading Silero VAD (human speech filter)...", flush=True)
        HUMAN_FILTER = HumanSpeechFilter(threshold=args.human_threshold)
        HUMAN_FILTER._ensure_loaded()
        HUMAN_THRESHOLD = args.human_threshold
        print(f"human filter: enabled (threshold={args.human_threshold})", flush=True)
    else:
        print("human filter: disabled", flush=True)

    if not args.no_telegram:
        NOTIFIER = TelegramNotifier(EVENTS, EVENTS_LOCK)
        if NOTIFIER.enabled:
            print("telegram: enabled, starting poll thread", flush=True)
            NOTIFIER.start_poll_loop()
            NOTIFIER.send("✅ Pet monitor server online. Send /status for a summary.")
        else:
            print("telegram: disabled (TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID missing)", flush=True)
            NOTIFIER = None

    print(f"ready.  POST audio/wav bytes to http://<laptop-ip>:{args.port}/analyze", flush=True)
    print(f"open    http://<laptop-ip>:{args.port}/events.html  in a browser for a live table\n", flush=True)

    app = build_app(species_default=args.species)
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
