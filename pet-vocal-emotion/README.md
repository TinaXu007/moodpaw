# pet-vocal-emotion

Two-stage pet vocalization analyzer.

- **Stage 1:** [emotion2vec_plus_base](https://github.com/ddlBoJack/emotion2vec) — 768-d embedding + 9-way emotion distribution.
- **Stage 2 (dog):** MLP head on the embedding → `bark` / `growl` / `grunt` (~79% test acc).
- **Stage 2 (cat):** [cat-alan](https://github.com/dogeplusplus/cat-alan) M5 pretrained → 10 cat emotions (Happy / Resting / Angry / Paining / Mother Call / Warning / Hunting / Fighting / Defence / Mating).
- **Verdict fusion:** combines stages into `WARNING` / `AGITATED` / `CALM` / `DISTRESS` with a human-readable detail.

## Setup

Requires Python 3.11 (PyTorch wheels + FunASR). One-shot script:

```bash
./setup.sh          # creates venv, installs deps, prewarms emotion2vec (~300MB)
./run_server.sh     # launches the analyzer server with demo-friendly defaults
```

Or manually:

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python demo.py
```

For the live demo runbook (XIAO + venue wifi + Telegram), see [DEMO.md](DEMO.md).

First run downloads emotion2vec (~300MB) to the Hugging Face cache. Subsequent runs are offline.

On first run if downloads stall, set `HF_HUB_DISABLE_XET=1` (the package sets this automatically).

## Python API

```python
from pet_emotion import PetAnalyzer
import soundfile as sf

analyzer = PetAnalyzer(weights_dir="weights")

# From a WAV file:
result = analyzer.analyze_file("samples/dog_growl.wav", species="dog")

# From a numpy array (e.g., captured from the XIAO ESP32-S3 mic):
audio, sr = sf.read("samples/dog_bark.wav")
result = analyzer.analyze_array(audio, sample_rate=sr, species="dog")

print(result["verdict"], "-", result["verdict_detail"])
# e.g. "WARNING - aggressive growl"
```

### Result schema

```python
{
    "species": "dog",                      # "dog" | "cat"
    "verdict": "WARNING",                  # WARNING | AGITATED | DISTRESS | CALM
    "verdict_detail": "aggressive growl",  # human-readable nuance, may be None
    "arousal": 0.0,                        # sum of angry+fearful+surprised+disgusted probs
    "emotions": {                          # emotion2vec output (Chinese/English labels)
        "生气/angry": 0.01, "恐惧/fearful": 0.0, "开心/happy": 0.98, ...
    },
    "dog_sound": {                         # only for species="dog"
        "label": "growl",
        "meaning": "aggressive / warning",
        "confidence": 0.62,
        "per_class": {"bark": 0.3, "growl": 0.62, "grunt": 0.08}
    },
    # OR (for species="cat"):
    "cat_emotion": {
        "label": "Happy",
        "confidence": 0.97,
        "per_class": {"Happy": 0.97, "Resting": 0.0, ...}
    },
}
```

## Human speech filter

The onboard mic picks up everything — including people talking. Before running the pet analyzer, the server runs **Silero VAD** (a ~1MB PyTorch model specifically trained on human speech) to reject speech clips.

- If `speech_probability >= 0.5` (tunable with `--human-threshold`), the clip is skipped with `verdict="HUMAN_SPEECH"`. No Telegram alert, no event flagged.
- The temp WAV is unlinked immediately after analysis, so nothing is persisted.
- Disable with `python scripts/server.py --no-human-filter` if you want to feed in speech for testing.

Verified on our samples: growl / bark / grunt / cat_meow all score `0.000` speech_prob.

## Alert policy

Only certain species-specific labels push a notification to the owner's phone. The rest are logged on the HTML table but don't buzz anyone.

| Species | Alert-worthy labels | Skipped (logged only) |
|---|---|---|
| Dog | `growl` | `bark`, `grunt` |
| Cat | `Angry`, `Paining`, `Fighting` | `Warning`, `Defence`, `Happy`, `Resting`, `Hunting`, `Mother Call`, `Mating` |

Dedupe is per-label (60s cooldown) so sustained growling doesn't spam. Edit `ALERT_CAT_LABELS` / `ALERT_DOG_LABELS` in `pet_emotion/verdict.py` to tune.

## Telegram notifications + interactive `/status`

The server can auto-alert the owner's phone on interesting events and respond to commands.

### 1. Create a bot
1. Message **`@BotFather`** on Telegram.
2. `/newbot` → pick a display name → pick a username ending in `bot`.
3. Copy the API token BotFather returns.

### 2. Get your chat ID
1. Message your new bot (any text).
2. Visit `https://api.telegram.org/bot<TOKEN>/getUpdates` in a browser.
3. Find the `chat.id` number in the JSON.

### 3. Configure
Create `.env` at the repo root (or `telegram.env` at your workspace root — both are auto-detected):
```
TELEGRAM_BOT_TOKEN=12345:AAH-...
TELEGRAM_CHAT_ID=987654321
```
`.env.example` is provided as a template. Both filenames are gitignored.

### 4. Behavior
- Server sends a startup confirmation, then auto-alerts on `WARNING` / `AGITATED` / `DISTRESS` with a 60s per-verdict cooldown (no spam during sustained events).
- Respond to commands from your chat:
  - `/status` — summary of the last 60 seconds.
  - `/status5m` — last 5 minutes.
  - `/help` — list commands.
- Run `python scripts/server.py --no-telegram` to disable even when env vars are present.

## Live wifi pipeline (XIAO → laptop → verdict)

End-to-end: the XIAO captures audio over wifi and POSTs it to a small Flask server on the laptop. The server runs `PetAnalyzer`, logs each verdict, and exposes a live HTML table.

### 1. Laptop side
```bash
pip install flask
python scripts/server.py --species dog      # listens on 0.0.0.0:8000
```

Find the laptop's LAN IP (firmware will POST to it):
```bash
ipconfig getifaddr en0          # macOS
ip addr                         # Linux
ipconfig                        # Windows
```

Open `http://<laptop-ip>:8000/events.html` in a browser to watch events live (auto-refresh every 3s, WARNING/AGITATED rows colored).

### 2. XIAO side

Flash `firmware/xiao_wifi_stream/xiao_wifi_stream.ino` after editing the three constants at the top:
```cpp
static const char* WIFI_SSID     = "YOUR_WIFI_SSID";
static const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
static const char* SERVER_URL    = "http://YOUR_LAPTOP_IP:8000/analyze?species=dog";
```

Arduino IDE flags are the same as the other sketch (board=XIAO_ESP32S3, PSRAM=OPI, USB CDC=Enabled). After upload, the USB serial monitor should print `wifi: ok, IP=...` then `ready.`, then a line per capture with the server's verdict reply.

### Protocol summary
| Direction | Method | Body | Purpose |
|---|---|---|---|
| XIAO → laptop | `POST /analyze?species=dog` | WAV bytes (16kHz mono PCM16 + RIFF header) | submit capture |
| laptop → XIAO | response | `{"verdict":"WARNING","detail":"aggressive growl","arousal":0.0,"specific":"dog_growl (0.62)"}` | verdict |
| browser | `GET /` | — | last 50 events as JSON |
| browser | `GET /events.html` | — | auto-refreshing HTML table |

### Known trade-offs
- **Periodic capture** (every 5s) is wasteful during silence. If you want event-driven capture, add a simple RMS gate in the XIAO `loop()` — trigger the POST only when frame RMS exceeds a threshold. About 15 lines of firmware change.
- Laptop must be on the same wifi and reachable. For demo off-network, either run the server on a phone hotspot (phone is both the router and the notifier) or deploy to a small cloud VM.
- No auth on the endpoint. Fine for a private hackathon wifi; don't leave it open on the public internet.

## Batch analyzing a folder (e.g., from an SD card dump)

```bash
python scripts/batch_analyze.py --dir /path/to/sd_dump --species dog --out report.csv
```

Writes a CSV with one row per WAV: `verdict`, `flag` (set when verdict is WARNING / AGITATED / DISTRESS), arousal, top emotion, specific label + confidence, error if any. Sort or filter in a spreadsheet to triage interesting events.

## XIAO ESP32-S3 end-to-end demo

Firmware in `firmware/xiao_mic_capture/` captures 3s of 16kHz PCM over USB serial on demand. Host script in `scripts/record_and_analyze.py` triggers a capture and runs the analyzer.

```bash
# flash the sketch (Arduino IDE, board=XIAO_ESP32S3, PSRAM=OPI, USB CDC=Enabled)
# then from the laptop:
pip install pyserial
python scripts/record_and_analyze.py --list                       # find the port
python scripts/record_and_analyze.py --port /dev/cu.usbmodem1101 --species dog
```

See `firmware/README.md` for wiring, pin mapping, and the serial protocol (no framing, fixed 96000 bytes).

## XIAO ESP32-S3 integration notes

The analyzer accepts any sample rate and auto-resamples to 16kHz internally. For best results from the XIAO PDM mic:

- Capture mono 16kHz PCM — matches training data, no resample cost.
- Send chunks of at least **2 seconds** of audio. Very short clips degrade emotion2vec quality.
- `analyze_array()` takes a numpy float32 array in range roughly `[-1, 1]`; if you receive int16 bytes, divide by `32768.0` first.
- Model loading is slow (~5–10s). Instantiate `PetAnalyzer` once and reuse for every chunk.

```python
# streaming-ish usage
analyzer = PetAnalyzer()  # load once

def on_audio_chunk(pcm_int16, sr=16000):
    audio = pcm_int16.astype("float32") / 32768.0
    return analyzer.analyze_array(audio, sample_rate=sr, species="dog")
```

## Handling noisy real-world audio

All training data was clean foreground vocalizations. Real mics pick up fan noise, HVAC, distant TV. The package applies these steps automatically in `analyze_array(..., preprocess=True)` (default):

1. **High-pass filter** at 80Hz — removes rumble, HVAC, cable noise.
2. **Voice activity detection** — RMS-based gate at −40 dBFS with a minimum 300ms active window. If no activity is detected, the analyzer short-circuits with `verdict="SILENT"` so you don't classify the fridge.
3. **Peak normalization** — only after VAD passes, scales the event to match training loudness.

Tune the gate for your environment:

```python
# Quieter room? lower the threshold (more sensitive, more false wakes)
result = analyzer.analyze_array(pcm, sr, species="dog", vad_threshold_db=-45)

# Already cleaned upstream? skip the built-in preprocessing.
result = analyzer.analyze_array(pcm, sr, species="dog", preprocess=False)
```

Or call preprocessing standalone (useful for debugging on the Pi / laptop before wiring the full pipeline):

```python
from pet_emotion import preprocess
pp = preprocess(pcm_float32, sr=16000, trim_to_active=True)
print(pp.has_voice_activity, pp.rms_db, pp.audio.shape)
```

**Known limits of the gate:**
- An RMS threshold alone cannot distinguish a dog bark from a loud TV. Consider adding a lightweight sound event detector (YAMNet has `Dog` / `Cat` classes) if false wakes are a problem.
- The 300ms minimum means very short yelps may be missed. Lower `min_active_ms` if needed.

## Classes

| Dog sound | Likely emotion |
|---|---|
| bark   | alert / excited |
| growl  | aggressive / warning |
| grunt  | content / relaxed |

| Cat emotion classes |
|---|
| Happy, Resting, Angry, Paining, Mother Call, Warning, Hunting, Fighting, Defence, Mating |

## Repo layout

```
pet-vocal-emotion/
├── pet_emotion/        # importable package
│   ├── pipeline.py     # PetAnalyzer (main class)
│   ├── models.py       # M5 + DogMLP
│   ├── verdict.py      # fusion logic
│   └── preprocess.py   # VAD + high-pass + normalize
├── weights/
│   ├── cat_m5.pt       # pretrained cat-alan (~390KB)
│   └── dog_mlp.pt      # trained dog head (~460KB)
├── samples/            # test WAVs for sanity check
├── scripts/            # reproducible training + tests
├── demo.py
├── requirements.txt
└── README.md
```

## Training (optional — you do not need this to run inference)

To retrain the dog MLP:

1. Install the Kaggle CLI, put your API token at `~/.kaggle/kaggle.json` (or set `KAGGLE_CONFIG_DIR`).
2. Run `python scripts/extract_embeddings.py` to download the dataset and compute embeddings.
3. Run `python scripts/train_mlp.py` to train and save `dog_mlp.pt`.

## Model credits

- emotion2vec: Ma et al., ACL 2024. [repo](https://github.com/ddlBoJack/emotion2vec)
- cat-alan: dogeplusplus. [repo](https://github.com/dogeplusplus/cat-alan)
- Cat classes and M5 weights from Pandeya, Kim & Lee, 2018.
- Dog training data: [shivarao100/dog-voice-emotion-dataset on Kaggle](https://www.kaggle.com/datasets/shivarao100/dog-voice-emotion-dataset) (Apache-2.0).
