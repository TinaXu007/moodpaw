# LifeTail AI — Repository Audit and Demo Roadmap

*Audit date: 2026-12-03. Every result below was run during this audit on the MacBook. No Jetson or XIAO hardware was connected.*

**Demo goal:** XIAO microphone → Wi-Fi upload → Jetson inference → SQLite memory → Telegram question and answer.

---

## 1. What is in the folder

| Path | What it is | Status | Recommended action |
|---|---|---|---|
| `server.py` (root) | Flask server: `POST /upload_audio` (+ `/analyze` alias, uncommitted), `GET /ping`. Speech filter → PetAnalyzer → Telegram. Events kept **in memory only** (last 100) | Works on Mac | Becomes the LifeTail server. Add SQLite, a worker queue and new endpoints |
| `test_saved_clips.py` | Runs the full pipeline offline over `audio_clips/` | Works | Keep it as the regression test |
| `pet-vocal-emotion/pet_emotion/` | Classifier package: `PetAnalyzer` (emotion2vec + cat M5 + dog MLP), Silero `HumanSpeechFilter`, `verdict.py`, `TelegramNotifier` (alerts + `/status` long-polling, one chat ID) | Works | Reuse it. It is the core of the system |
| `pet-vocal-emotion/weights/` | `cat_m5.pt` (cat-alan, 10 emotion classes), `dog_mlp.pt` | Loads | Keep as the **baseline**. Do not overwrite |
| `pet-vocal-emotion/scripts/server.py` | Older duplicate server (`/analyze`, `/events.html` live table) | Duplicate | Merge `/events.html` into the root server, then retire this file |
| `pet-vocal-emotion/firmware/xiao_wifi_stream/` | Sketch that captures 3 s every 5 s and POSTs a WAV. No trigger | **Not the firmware you actually used** | Keep only as reference |
| `~/Documents/Arduino/MoodPaw_audiosave/` (**outside the repo**) | The firmware you actually ran: a level trigger (`AUDIO_THRESHOLD=700`) records 15 s to the SD card, then uploads to `/upload_audio`. Matches the 15 s clips | Real firmware, **not under Git**, Wi-Fi password hard-coded | Copy it into `firmware/lifetail_xiao/` and move the credentials to a gitignored `secrets.h` |
| `pet-vocal-emotion/venv/` (1.1 GB) | Python 3.11 env. emotion2vec and Silero VAD are cached and run offline | Works on Mac only | Rebuild on the Jetson (do not copy it) |
| `audio_clips/` (69 MB, gitignored) | 160 real XIAO uploads: 136 × 15 s at 16 kHz, plus 1 s tests and 44.1 kHz test injections. 2 files are empty | Unlabeled | Label the ones that really contain your cat. This is your first personal dataset |
| `Test Data/` (86 MB) | **Not test data.** It is a copy of a Raspberry Pi OS boot partition (`kernel8.img`, `*.dtb`, `config.txt`). Its `clip.wav` is unreadable | Unrelated | Move it out of the project |
| Root `.pptx` ×4, `.pdf` ×2, `Mood Paw.mp4` (174 MB), `.png` | Pitch decks, business plan, demo video | Untracked | Move to `docs/pitch/`. Keep the video and decks out of Git (too large) |
| `telegram.env` | Bot token and chat ID | Gitignored, never committed ✅ | Keep. Add `.env.example` at the root |

---

## 2. What works today (verified)

Commands are in §7.

1. **The environment runs offline on the Mac.** It uses Python 3.11.15, and emotion2vec plus Silero VAD load from the cache.
2. **The reference cat sample classifies correctly.** `samples/cat_happy.wav` → `Happy (0.97)`, verdict CALM.
3. **On your real XIAO recordings, the cat emotion output is not usable yet.** I ran all 160 clips with `--species cat`:

   | Outcome | Clips |
   |---|---|
   | DISTRESS — `Fighting` (median confidence **1.00**) | 122 |
   | DISTRESS — `Warning` | 9 |
   | Rejected as human speech | 26 |
   | CALM | 3 |
   | Error (empty file) | 2 |
   | **Telegram alerts that would fire** | **122** |

   **Root causes found:**
   - **DC offset.** Every XIAO clip sits at about +0.04 DC. With the offset removed, the actual signal is about −43 dBFS, which is a quiet room.
   - **The cat M5 model always picks an emotion.** It has no "not a cat" output, so it confidently labels anything:

     | Input | Prediction |
     |---|---|
     | Constant 0.04 | `Warning` (1.00) |
     | Pure silence | `Defence` (0.73) |
     | Same 160 clips, DC removed | 133 become `Hunting` |

     A confidence threshold cannot fix this.
   - **Possible sample-rate mismatch.** The reference sample is 44.1 kHz, but the XIAO records at 16 kHz. The M5 takes the raw waveform without resampling. The rate it was trained at still needs to be checked against the cat-alan repo.

   **Conclusion:** the system needs (a) DC removal, (b) an energy gate, and (c) a real **cat / not-cat sound detector** before any emotion label is shown. Without a cat detected, the output must be `unknown`. There is no YAMNet or other pet detector in the repo today, even though earlier notes mention one.

---

## 3. Spec vs. reality

| Spec component | Status |
|---|---|
| XIAO microphone capture with level trigger | ✅ exists, outside the repo |
| WAV upload over Wi-Fi | ✅ (`/upload_audio`, raw body + `X-*` headers) |
| Recording ID, timestamp, device auth, retries, heartbeat, offline buffer | ❌ |
| Human speech filter (Silero) | ✅ |
| Pet / non-pet detector | ❌ **critical gap** |
| Vocalization type (meow / purr / hiss …) | ❌ |
| Emotion estimate | ⚠️ model runs, but is unreliable on real audio (see §2) |
| `unknown` when the evidence is weak | ❌ |
| Background inference queue | ❌ (inference runs inside the HTTP request) |
| SQLite persistent memory | ❌ (in-memory deque, lost on restart) |
| Telegram alerts + `/status` | ✅ basic (single chat ID, which already works as a one-user allowlist) |
| `/today` `/last` `/audio` `/week` `/twin` `/device`, natural-language questions | ❌ |
| Behavioral baselines / digital twin | ❌ |
| Jetson deployment, systemd | ❌ (nothing Jetson-specific in the repo yet) |
| Camera disabled | ✅ no camera code in any LifeTail sketch |
| Tests | ⚠️ only the `test_saved_clips.py` smoke script |

---

## 4. Step-by-step plan to a working demo

Ordered so that **every step ends in something you can show**. The Mac can host the server at any point, so the Jetson is never a blocker for the demo.

**Who does what:**
- 🧑 **You:** hardware, physical setup, accounts, labeling your cat's audio.
- 🤖 **Claude Code:** code, tests, docs.

### Step 1 — Clean up the repo 🤖 *(about 1 hour)*
- Move the pitch files to `docs/pitch/` and move `Test Data/` out of the project.
- Copy `MoodPaw_audiosave.ino` into `firmware/lifetail_xiao/` with credentials moved to `secrets.h` (gitignored).
- Add a root `.env.example`.
- Commit the pending `/analyze` alias. Tag the current state `moodpaw-baseline`.

**Done when:** `git status` is clean, and the baseline can be recovered from the tag.

### Step 2 — Make the AI output trustworthy 🤖 (+🧑 labeling) *(1–2 days)*
1. Server-side DC removal and an energy gate (below the threshold → `silent`, not stored as a pet event).
2. Add a **cat sound detector**. Recommended: **PANNs CNN14** (PyTorch, AudioSet labels including *Cat, Meow, Purr, Hiss, Caterwaul*).
   - It respects the repo's "no TensorFlow" rule, unlike YAMNet.
   - It gives you a **vocalization type** for free: meow / purr / hiss / yowl.
   - It is about 300 MB of weights and runs on the Jetson GPU.
3. Run the M5 emotion model **only on clips the detector accepts as cat**, trimmed to the active segment.
   - Label its output as *"estimated, experimental"*.
   - Map `Paining` → "possible distress-associated vocalization".
   - Low confidence → `unknown`.
4. 🧑 **Label 50–100 clips** from `audio_clips/` plus new recordings of your cat: cat / not-cat, and meow / purr / hiss / other.
5. 🤖 Evaluation script: precision and recall for cat detection, false-alert rate, confusion matrix. Report the real numbers.

**Done when:** the 160 old clips produce roughly 0 false "Fighting" alerts, and played cat sounds are detected.

### Step 3 — Persistent memory (SQLite) 🤖 *(1 day)*
- Tables to start with: `pets`, `devices`, `recordings`, `observations`, `notifications`, `device_status`. Add the others in Step 6.
- New `POST /api/v1/audio/upload`:
  - device token check
  - `recording_id` for duplicate detection
  - size and duration validation
- Keep `/upload_audio` working for the old firmware.
- Background worker thread with a bounded queue. Unprocessed recordings are re-queued after a restart.
- Clips with human speech: store the label only, **delete the audio**.

**Done when:** you restart the server, and the history is still there.

### Step 4 — Telegram assistant 🤖 *(1–2 days)*
- **Commands:** `/status`, `/last`, `/today`, `/emotion`, `/audio` (sends the latest cat-only clip as a voice message), `/device`, `/help`.
- **Allowlist:** `TELEGRAM_ALLOWED_USER_IDS`. Everyone else is ignored.
- **Every answer includes:** the timestamp, the age of the observation, the confidence, and the device state. It also includes the line *"silence doesn't tell me how your cat is"* when relevant.
- **Natural language** through keyword/intent rules that call only the restricted tool functions from spec §10.4. Examples: "how is my cat", "did she meow today", "send me the recording", "is the mic connected". No LLM yet.
- **Alerts:**
  - require N distress-associated detections within M minutes
  - cooldown and deduplication
  - device offline alert

**Done when:** you can ask your phone "how is my cat doing?" and get a grounded answer from the database.

### Step 5 — XIAO firmware upgrade 🧑 flash + 🤖 code *(1 day)*
- Start from `MoodPaw_audiosave.ino`:
  - DC-offset removal on the device (optional; the server handles it too)
  - shorter clips: **5 s** with a 1 s pre-trigger
- Upload headers: device ID, recording ID, timestamp, firmware version, and the auth token.
- Heartbeat every 60 s.
- Retry with backoff, and delete from SD **only after the server acknowledges**.
- No camera initialization.

**Done when:** you unplug the server's Wi-Fi for 2 minutes, and the queued clips upload afterward.

### Step 6 — Jetson Orin Nano deployment 🧑 hardware + 🤖 scripts *(1–2 days)*
1. 🧑 Flash JetPack 6.x to the 128 GB microSD, then set up Wi-Fi and SSH from the Mac.
   - Check the version with `cat /etc/nv_tegra_release`.
   - JetPack 6 ships Python 3.10, not 3.11. The code needs to be tested on 3.10.
2. 🤖 `scripts/setup_jetson.sh`:
   - NVIDIA's PyTorch wheel that matches your JetPack (do **not** `pip install torch` from PyPI)
   - funasr, silero-vad, panns
   - pre-download all models so the system runs offline
3. Reproduce the Mac baseline results on the Jetson (same clips → same labels), and record the latency.
4. `deployment/lifetail.service` (systemd) so the system auto-starts after a reboot.
5. Point the XIAO at the Jetson's IP. Reserve that IP in the router (DHCP reservation).

**Done when:** you power-cycle the Jetson, and Telegram says "LifeTail is online" without you touching it.

### Step 7 — Digital twin lite 🤖 *(1–2 days, after a few days of real data)*
- Daily summaries, plus a per-hour vocalization histogram and a category distribution, for the **last 7 days vs. today**.
- `/week`, `/compare`, `/twin`: a profile card showing typical active hours, the most common vocalization, average duration, and the number of saved memories.
- Baseline deviation flags that account for data gaps: device offline ≠ quiet cat.
- 🧑 **Let the device run at home with your cat for 3–7 days before the demo.** The history shown in the demo must be real, not generated.

### Step 8 — Demo package 🤖 + 🧑 rehearsal
- `DEMO.md` runbook for LifeTail.
- Fallback: `demo_inject.py`, which replays **real recorded cat clips** if the venue Wi-Fi fails. Present it honestly as a replay.
- Rehearse twice on the venue-like network: a 2.4 GHz hotspot from your phone.

---

## 5. Suggested 5-minute demo script

1. **Hardware.** Show the bell enclosure with the XIAO inside and the Jetson. Say clearly: *"Audio only — no camera. All AI runs on the Jetson, in the room."*
2. **Show a human voice is filtered.** Talk near the bell → nothing is saved (show `/last` is unchanged, or the server log saying `human speech → discarded`).
3. **Show a cat sound is detected.** Play a cat meow (real recording) near the bell. Within about 5 s, the server log shows *cat detected → meow → estimate*.
4. **Ask the phone:**
   - *"How is my cat doing?"* → a grounded answer with a timestamp and confidence.
   - `/audio` → the clip plays back on the phone.
5. **Show an alert.** Play repeated hiss/yowl recordings → the phone receives *"possible distress-associated vocalizations (3 in 2 min)"*.
6. **Show the memory.** `/week` and `/twin` show the real days of home data from Step 7: *"She is most vocal at 7–8 AM; today she's quieter than her baseline."*
7. **Show it recovers.** Unplug and replug the Jetson → *"LifeTail is online"*, and the history is still there.

---

## 6. Open questions for you

1. **Deadline.** When is the demo? This decides whether Step 7 (multi-day home data) fits.
2. **Cat audio.** Do any of the 160 clips in `audio_clips/` contain your cat, or were they mostly test/room audio? Will a real cat be available to record at home?
3. **Jetson.** Has JetPack been flashed yet? Which version?
4. **Telegram.** Is it just you, or should other family or team members be allowlisted?
5. **Dog support.** Should the dog path stay in the code (it works, 79% test accuracy), or be removed for a cat-only product?

---

## 7. Commands to reproduce this audit

```bash
cd ~/Desktop/Hackathon/StarkHack
export HF_HUB_OFFLINE=1
pet-vocal-emotion/venv/bin/python test_saved_clips.py --species cat --file pet-vocal-emotion/samples/cat_happy.wav
pet-vocal-emotion/venv/bin/python test_saved_clips.py --species cat --limit 0
```
