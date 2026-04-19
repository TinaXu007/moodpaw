# MoodPaw

A wifi-connected pet mood monitor: a XIAO ESP32-S3 Sense listens for your pet,
streams audio to a laptop, runs it through a two-stage emotion classifier, and
sends a Telegram alert to your phone when your pet is agitated or distressed.

Built for **StarkHacks 2026**.

---

## How it works

```
 XIAO ESP32-S3 Sense           Laptop (Flask server)            Your phone
 ────────────────────          ───────────────────────          ──────────
  PDM mic → 15s WAV            /upload_audio (POST raw PCM)
        │                             │
        └────── wifi ────────────────►│
                                      ├─ Silero VAD → drop human speech
                                      ├─ emotion2vec → 768-d embedding
                                      ├─ DogMLP  (bark / growl / grunt)
                                      │    or CatM5 (10 emotion classes)
                                      ├─ verdict fusion
                                      │    (WARNING / AGITATED / DISTRESS / CALM)
                                      └─ Telegram alert ────────► 🐾
```

The heavy models run on the laptop — the XIAO just captures audio and POSTs
raw PCM bytes.

---

## Quick start

### 1. Install deps (one-time, ~5 min, ~300 MB download)

```bash
cd pet-vocal-emotion
./setup.sh
```

This creates `pet-vocal-emotion/venv/`, installs torch + funasr + silero-vad,
and prewarms the emotion2vec model.

### 2. Configure Telegram (optional, enables phone alerts)

Create `telegram.env` at the repo root:

```
TELEGRAM_BOT_TOKEN=<your token from @BotFather>
TELEGRAM_CHAT_ID=<your chat id>
DEFAULT_SPECIES=dog        # or cat
```

Skip this file and the server still classifies — just no phone push.

### 3. Run the server

```bash
source pet-vocal-emotion/venv/bin/activate
python server.py
```

Listens on `0.0.0.0:8000`. Health check: `curl http://localhost:8000/ping`.

### 4. Flash the XIAO

Edit wifi SSID / password / server IP at the top of
`pet-vocal-emotion/firmware/xiao_wifi_stream/xiao_wifi_stream.ino`, then flash
from Arduino IDE 2.x with `PSRAM = OPI PSRAM`.

### 5. Smoke test without hardware

Replay saved clips through the full pipeline:

```bash
python test_saved_clips.py --species dog --limit 10
```

---

## Project layout

```
.
├── server.py              # Flask server — /upload_audio + Telegram wiring
├── test_saved_clips.py    # offline pipeline test over audio_clips/
├── requirements.txt       # just flask (heavy deps live in pet-vocal-emotion/venv)
├── telegram.env           # secrets (gitignored)
├── audio_clips/           # uploaded WAVs (gitignored, auto-created)
└── pet-vocal-emotion/     # vendored classifier package
    ├── pet_emotion/       # importable package: pipeline, models, verdict, …
    ├── weights/           # cat_m5.pt, dog_mlp.pt
    ├── firmware/          # XIAO ESP32-S3 Arduino sketches
    ├── samples/           # reference WAVs for smoke tests
    └── CLAUDE.md          # deep-dive notes on the classifier internals
```

---

## Credits

The classifier core is a vendored copy of
[`wxl387/pet-vocal-emotion`](https://github.com/wxl387/pet-vocal-emotion),
which bundles:

- [emotion2vec](https://github.com/ddlBoJack/emotion2vec) (audio foundation)
- cat-alan M5 pretrained CNN for cat emotions
- our own 3-class MLP for dog sounds (bark / growl / grunt, ~79% test acc)
- [Silero VAD](https://github.com/snakers4/silero-vad) for human-speech filtering

See `pet-vocal-emotion/README.md` and `pet-vocal-emotion/CLAUDE.md` for the
classifier's own docs.
