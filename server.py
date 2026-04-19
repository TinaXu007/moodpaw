import os
import sys
import threading
import wave
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request

_HERE = Path(__file__).resolve().parent
_PVE = _HERE / "pet-vocal-emotion"
sys.path.insert(0, str(_PVE))

from pet_emotion.human_filter import HumanSpeechFilter
from pet_emotion.notify import TelegramNotifier, load_env_file
from pet_emotion.pipeline import PetAnalyzer

for _candidate in (_HERE / "telegram.env", _HERE / ".env", _PVE / ".env"):
    if load_env_file(str(_candidate)):
        print(f"loaded env from {_candidate}")
        break

app = Flask(__name__)
SAVE_DIR = _HERE / "audio_clips"
SAVE_DIR.mkdir(exist_ok=True)

HUMAN_SPEECH_THRESHOLD = 0.5
DEFAULT_SPECIES = os.environ.get("DEFAULT_SPECIES", "dog").lower()
if DEFAULT_SPECIES not in ("dog", "cat"):
    raise SystemExit(f"DEFAULT_SPECIES must be 'dog' or 'cat', got {DEFAULT_SPECIES!r}")

EVENTS: deque = deque(maxlen=100)
EVENTS_LOCK = threading.Lock()

print("loading PetAnalyzer (emotion2vec + cat M5 + dog MLP)...")
ANALYZER = PetAnalyzer(weights_dir=str(_PVE / "weights"))
print("loading Silero VAD (human-speech filter)...")
HUMAN_FILTER = HumanSpeechFilter()
NOTIFIER = TelegramNotifier(EVENTS, EVENTS_LOCK)
if NOTIFIER.enabled:
    NOTIFIER.start_poll_loop()
    NOTIFIER.send("🐾 Pet monitor server is up. Send /help for commands.")
    print("telegram: enabled")
else:
    print("telegram: disabled (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set)")
print("models ready.")


def save_pcm_as_wav(raw_bytes: bytes, path: str, sample_rate: int, channels: int, bits_per_sample: int):
    sampwidth = bits_per_sample // 8
    with wave.open(path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        wf.writeframes(raw_bytes)


def pcm_to_float32(raw_bytes: bytes, bits_per_sample: int, channels: int) -> np.ndarray:
    if bits_per_sample == 16:
        audio = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    elif bits_per_sample == 32:
        audio = np.frombuffer(raw_bytes, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif bits_per_sample == 8:
        audio = (np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported bits_per_sample: {bits_per_sample}")
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio


@app.route("/ping", methods=["GET"])
def ping():
    return jsonify({"status": "ok"})


@app.route("/upload_audio", methods=["POST"])
def upload_audio():
    raw = request.get_data()

    sample_rate = int(request.headers.get("X-Sample-Rate", 16000))
    bits_per_sample = int(request.headers.get("X-Bits-Per-Sample", 16))
    channels = int(request.headers.get("X-Channels", 1))
    audio_level = request.headers.get("X-Audio-Level", "unknown")
    device = request.headers.get("X-Device", "unknown")

    species = DEFAULT_SPECIES

    now = datetime.now()
    timestamp = now.strftime("%Y%m%d_%H%M%S_%f")
    wav_name = f"{device}_{timestamp}.wav"
    wav_path = str(SAVE_DIR / wav_name)

    save_pcm_as_wav(raw, wav_path, sample_rate, channels, bits_per_sample)

    print("Received audio clip")
    print("device:", device)
    print("audio_level:", audio_level)
    print("bytes:", len(raw))
    print("saved:", wav_path)
    print("species:", species)

    response = {
        "received": True,
        "saved_file": wav_name,
        "bytes": len(raw),
        "audio_level": audio_level,
        "species": species,
    }
    event = {
        "time": now.isoformat(timespec="seconds"),
        "client": request.remote_addr,
        "device": device,
        "species": species,
        "saved_file": wav_name,
        "bytes": len(raw),
    }

    try:
        audio_f32 = pcm_to_float32(raw, bits_per_sample, channels)
        speech_prob = HUMAN_FILTER.speech_probability(audio_f32, sample_rate)

        if speech_prob >= HUMAN_SPEECH_THRESHOLD:
            verdict, detail = "HUMAN_SPEECH", f"rejected, speech_prob={speech_prob:.2f}"
            print(f"verdict: {verdict} ({detail})")
            event.update({
                "verdict": verdict,
                "verdict_detail": detail,
                "speech_prob": round(speech_prob, 3),
                "specific": None,
                "specific_label": None,
            })
            with EVENTS_LOCK:
                EVENTS.append(event)
            response.update({
                "verdict": verdict,
                "verdict_detail": detail,
                "speech_prob": round(speech_prob, 3),
            })
            return jsonify(response)

        result = ANALYZER.analyze_file(wav_path, species=species)
        verdict = result["verdict"]
        detail = result["verdict_detail"]
        arousal = float(result["arousal"])

        if species == "dog":
            sound = result["dog_sound"]
            specific_label = sound["label"].replace("dog_", "")
        else:
            sound = result["cat_emotion"]
            specific_label = sound["label"]
        raw_label = sound["label"]
        specific_conf = float(sound["confidence"])
        specific = f"{raw_label} ({specific_conf:.2f})"

        print(f"verdict: {verdict} ({detail})")
        print(f"specific: {specific}")
        print(f"arousal: {arousal:.3f}")

        event.update({
            "verdict": verdict,
            "verdict_detail": detail,
            "arousal": round(arousal, 3),
            "specific": specific,
            "specific_label": specific_label,
            "specific_confidence": round(specific_conf, 3),
            "speech_prob": round(speech_prob, 3),
        })
        with EVENTS_LOCK:
            EVENTS.append(event)
        NOTIFIER.maybe_notify(event)

        response.update({
            "verdict": verdict,
            "verdict_detail": detail,
            "arousal": round(arousal, 3),
            "specific": specific,
            "specific_label": specific_label,
            "specific_confidence": round(specific_conf, 3),
            "speech_prob": round(speech_prob, 3),
        })
    except Exception as e:
        print(f"classification error: {e}")
        event.update({"verdict": "ERROR", "verdict_detail": str(e)})
        with EVENTS_LOCK:
            EVENTS.append(event)
        response.update({"verdict": "ERROR", "verdict_detail": str(e)})

    return jsonify(response)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True, use_reloader=False)
