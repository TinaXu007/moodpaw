# CLAUDE.md

Context for Claude Code (and any new contributor) picking up this repo.

---

## What this is

A two-stage pet vocalization emotion analyzer for the StarkHacks 2026 demo.

- **Hardware:** XIAO ESP32-S3 **Sense** (onboard PDM mic, wifi).
- **Pipeline:** mic → wifi → laptop Flask server → `PetAnalyzer` → Telegram alert on the owner's phone.
- **Models:** emotion2vec (human-speech foundation, used for embeddings) + a small MLP on dog sounds + cat-alan M5 pretrained for cat emotions.

The heavy models run on the laptop, **not on the board** — the ESP32 just captures audio and POSTs WAV bytes over wifi.

---

## Quick start (fresh clone)

```bash
cd pet-vocal-emotion
./setup.sh              # venv, deps, prewarms emotion2vec (~300MB) + Silero VAD
./run_server.sh         # prints laptop IP, starts analyzer + telegram bot

# separate terminal — smoke test without hardware
source venv/bin/activate
python scripts/demo_inject.py --once       # should produce one Telegram alert
```

For the full demo runbook see `DEMO.md`.

---

## Architecture

```
                                      ┌─────────────────────────────┐
 XIAO ESP32-S3 Sense ──wifi POST──→   │ Flask server (laptop)       │
    (PDM mic, 5s WAV)                 │                             │
                                      │ 1. Silero VAD               │─→ HUMAN → drop
                                      │ 2. PetAnalyzer              │
                                      │    • emotion2vec → 768-d    │
                                      │    • DogMLP or cat-alan M5  │
                                      │ 3. verdict fusion           │
                                      │ 4. should_alert? → Telegram │─→ owner phone
                                      │ 5. append to event log      │─→ /events.html
                                      └─────────────────────────────┘
```

---

## Key files

| Path | What it does |
|---|---|
| `pet_emotion/pipeline.py` | `PetAnalyzer` — loads models once, exposes `analyze_file()` / `analyze_array()` |
| `pet_emotion/models.py` | `M5` (cat CNN) + `DogMLP` architectures |
| `pet_emotion/verdict.py` | `fuse_verdict()`, `should_alert()`, `ALERT_*_LABELS` |
| `pet_emotion/preprocess.py` | high-pass, peak-normalize, RMS-based VAD |
| `pet_emotion/human_filter.py` | Silero VAD — rejects human speech clips |
| `pet_emotion/notify.py` | Telegram outbound alerts + inbound `/status` polling |
| `weights/cat_m5.pt` | Pretrained cat-alan M5 (10 classes) — **do not retrain** |
| `weights/dog_mlp.pt` | Our trained dog MLP (bark/growl/grunt, 79% test) |
| `scripts/server.py` | Flask app; run via `./run_server.sh` |
| `scripts/demo_inject.py` | Hardware-fallback: POSTs sample WAVs to the server |
| `scripts/batch_analyze.py` | Offline CSV report over a folder of WAVs (e.g., SD dump) |
| `scripts/extract_embeddings.py`, `scripts/train_mlp.py` | Training pipeline (used once, kept for reproducibility) |
| `firmware/xiao_wifi_stream/` | **Primary** firmware — wifi streamer for the demo |
| `firmware/xiao_mic_capture/` | Older serial-only firmware, kept as fallback / reference |
| `samples/` | Four WAVs for smoke tests — do not delete |

---

## Environment expectations

- **Python 3.11** — PyTorch and FunASR wheels work cleanly. 3.12+ often fails.
  Install via Homebrew: `brew install python@3.11`. `setup.sh` probes for it.
- **PSRAM = OPI PSRAM** in Arduino IDE for any XIAO ESP32-S3 Sense sketch. QSPI hangs on boot.
- **HF_HUB_DISABLE_XET=1** — set automatically by `pet_emotion.pipeline`. The Xet protocol stalled emotion2vec downloads at ~192MB during development.
- **Venue wifi 2.4 GHz** — the ESP32 radio does not do 5 GHz. Both laptop and XIAO must be on the 2.4 GHz SSID.
- **Apple Continuity / Hotspot bug:** if macOS shows `192.0.0.2/32` on `en0`, the iPhone Continuity feature is hijacking wifi. Toggle Bluetooth off or reboot the Mac.

---

## Env / secrets

- `telegram.env` lives **outside** the repo at the workspace root, or `.env` inside the repo. Both are gitignored. Auto-discovered by `scripts/server.py`.
- Format:
  ```
  TELEGRAM_BOT_TOKEN=...
  TELEGRAM_CHAT_ID=...
  ```
- `.env.example` is the template.
- **Never commit a real token.** If one leaks, revoke it via @BotFather (`/revoke`), then regenerate.

---

## Common workflows

### Run a demo locally
`./run_server.sh` in one terminal, `python scripts/demo_inject.py --interval 15` in another. Watch Telegram + `http://localhost:8000/events.html`.

### Test a single WAV
`python demo.py` (fixed samples) or `python -c "from pet_emotion import PetAnalyzer; print(PetAnalyzer().analyze_file('path/to.wav', species='dog'))"`.

### Add a new species / label
Edit `pet_emotion/verdict.py` (`ALERT_*` sets, `fuse_verdict`). Don't touch weights.

### Retrain the dog MLP
Only if you want to change the 3-class scheme. Requires Kaggle API token at `~/.kaggle/kaggle.json`:
```bash
kaggle datasets download -d shivarao100/dog-voice-emotion-dataset -p dog_dataset --unzip
python scripts/extract_embeddings.py      # ~2 min, writes embeddings/
python scripts/train_mlp.py               # <1 min on CPU, writes dog_mlp_best.pt
cp dog_mlp_best.pt weights/dog_mlp.pt     # promote
```

### Flash the XIAO
Edit 3 constants at the top of `firmware/xiao_wifi_stream/xiao_wifi_stream.ino`, flash from Arduino IDE 2.x with PSRAM=OPI.

---

## What's built (current state)

- ✅ Cat emotions (10 classes) via cat-alan M5 — inference working
- ✅ Dog sounds (bark/growl/grunt) via emotion2vec + MLP — 79% test acc
- ✅ Verdict fusion → WARNING / AGITATED / DISTRESS / CALM
- ✅ Preprocess: high-pass, RMS VAD, peak normalize
- ✅ Silero VAD rejecting human speech
- ✅ Narrow alert policy: dog→growl, cat→Angry/Paining/Fighting
- ✅ XIAO wifi firmware uploading 5s WAVs to laptop
- ✅ Flask server, live HTML event table, Telegram outbound alerts, inbound `/status`
- ✅ Demo toolkit: `setup.sh`, `run_server.sh`, `demo_inject.py`, `DEMO.md`

## What's likely next

- RMS-gated capture on the XIAO (avoid uploading silence) — ~15 firmware lines
- Sound-event detector as a *second* gate (e.g., YAMNet Dog/Cat class) to reject non-speech non-pet noise (TV, music)
- Confidence-weighted summary in `/status` (currently just counts)
- Attach the actual WAV clip to Telegram alerts (Telegram `sendVoice` API)

---

## Conventions

- **Don't retrain models casually.** Weights in `weights/` are authoritative. Only retrain if changing class schema.
- **Don't add heavy deps.** Preserve the small footprint — no tensorflow, no transformers. Stick to torch + funasr + scipy + flask.
- **Commit messages:** summarize *why* (not just what). Include a `Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>` line when Claude Code helped.
- **Scripts are CLI tools.** Importable package code lives in `pet_emotion/`. Keep the split.
- **Don't commit secrets.** `.env`, `telegram.env`, `kaggle.json` are all gitignored.

---

## Troubleshooting (quick)

Full table with more symptoms in `DEMO.md`.

- `telegram: disabled` — env file not found or incomplete. Look for `loaded env from ...` line at server startup.
- Server stalls during `setup.sh` model download — cancel, retry. Persistent? Ensure `HF_HUB_DISABLE_XET=1`.
- XIAO `wifi: FAILED` — venue wifi is 5 GHz or password wrong.
- All verdicts `SILENT` — speaker too far / muted; check `rms_db` in the server log. Aim for > -40.
- All verdicts `HUMAN_SPEECH` — threshold too aggressive; try `./run_server.sh --human-threshold 0.7`.

---

## Further reading in this repo

- `README.md` — user-facing overview and API docs
- `DEMO.md` — live demo runbook (setup + order of operations + fallback plan)
- `firmware/README.md` — flashing flags, pin mapping, serial protocol
