# LifeTail AI — Demo Runbook (MacBook as the edge server)

**What the demo shows:**

XIAO microphone → Wi-Fi upload → server inference → SQLite memory → Telegram question and answer.

Tonight the server runs on the **MacBook**. The code is the same code that will later run on the Jetson Orin Nano. Only the computer changes.

---

## 0. One-time setup (≈5 min)

1. Optional: give your cat a name. Add this line to `telegram.env`:

   ```
   PET_NAME=Mochi
   ```

2. Load the history from your 160 saved recordings. This is already done if `data/lifetail.db` exists.

   ```bash
   cd ~/Desktop/Hackathon/StarkHack
   source pet-vocal-emotion/venv/bin/activate
   python scripts/import_clips.py
   ```

   Each clip keeps its **real recording time** (April 18–19), and these clips never trigger alerts.

3. Run the tests:

   ```bash
   python -m unittest discover -s tests
   ```

   Expected: `Ran 21 tests ... OK`.

## 1. Point the XIAO at the Mac

1. Find the Mac's IP address:

   ```bash
   ipconfig getifaddr en0
   ```

2. Open `~/Documents/Arduino/MoodPaw_audiosave/MoodPaw_audiosave.ino` and replace `10.10.9.236` **everywhere** it appears (3 places: `serverUrl`, `host`, and the `Host:` header line) with that IP.
3. Check the Wi-Fi name and password. The Mac and the XIAO must be on the **same 2.4 GHz network**. A phone hotspot works well.
4. Flash with: Board `XIAO_ESP32S3`, PSRAM `OPI PSRAM`. Open the Serial Monitor at 115200.
5. When macOS asks whether Python can accept incoming connections, click **Allow**.

## 2. Start the server

```bash
source pet-vocal-emotion/venv/bin/activate
python server.py
```

- Wait for `ready on 0.0.0.0:8000`. Telegram receives *"LifeTail AI is online…"*.
- Open <http://127.0.0.1:8000/events.html> in a browser. It is a live table, good to show on screen.

## 3. Shot list for the recording (≈4 min)

| # | Action | What appears |
|---|---|---|
| 1 | Show the bell enclosure, the XIAO and the Jetson. Say: *"Audio only, no camera. All AI runs locally."* | — |
| 2 | Telegram: `/twin` | Digital-twin profile built from earlier real recordings (event count, active hours, label mix) |
| 3 | **Speak** near the XIAO for 5 s | Table: `human_speech` row. The audio is deleted, only the label is kept |
| 4 | **Play a cat fight / hiss sound** (Spotify) near the XIAO for ~40 s | Two 15 s clips → rows with `pet_vocal` and `Fighting` → Telegram **alert** (needs 2 detections within 5 min) |
| 5 | Ask *"How is my cat doing right now?"* | Answer with the time, confidence and sensor state |
| 6 | Send `/audio` | The clip plays back as a voice message |
| 7 | Ask *"Did my cat cry today?"*, then *"Has my cat been more vocal than usual?"* | Today's summary, and today vs. the personal baseline |
| 8 | Ask *"Is the microphone still connected?"* | Device and server health |
| 9 | Stop the server (Ctrl-C), start it again, send `/today` | Memory survived the restart |

**Other questions that work:**
- "When did my cat last meow?"
- "Show me yesterday's memories"
- "Send me the latest recording"
- "How has my cat's voice changed this month?"
- `/week`, `/emotion`, `/memory`, `/help`

## 4. If the XIAO or Wi-Fi fails: replay real recordings

```bash
python scripts/replay_clips.py --count 2 --interval 5
```

This sends real saved clips through the same pipeline. They are marked `source=replay` in the table, so say *"replaying recorded clips"* on camera.

## 5. Troubleshooting

| Symptom | Fix |
|---|---|
| No `[upload]` line when sound plays | The XIAO still has the old IP, or is on a different Wi-Fi network. Check its Serial Monitor for `Server connect failed` |
| `telegram: disabled` | `telegram.env` is missing a token or chat ID |
| The bot doesn't answer you | Your Telegram user ID must equal `TELEGRAM_CHAT_ID`, or be listed in `TELEGRAM_ALLOWED_USER_IDS` |
| Alert doesn't fire | It needs 2 `Fighting` / `Angry` / `Paining` detections within 5 min, and 10 min between alerts. For filming, set `LIFETAIL_ALERT_COOLDOWN_MIN=1` in `telegram.env` |
| Everything shows `silent` | The sound is too quiet. Move the speaker closer |

## 6. Say these limitations honestly in the report

- **No cat / not-cat detector yet.** A loudness gate rejects background-only clips (it fixed the DC-offset false "Fighting" labels), and Silero rejects human speech. TV, music or other animals would still reach the cat model.
- **The emotion labels come from the pretrained cat-alan M5 baseline model.**
  - It was not retrained or validated on this XIAO microphone.
  - It always picks one of 10 classes, even for non-cat sounds.
  - Labels below 60% confidence are shown as *unknown*.
  - Nothing is presented as a diagnosis.
- **The test audio was cat-fight sounds played from Spotify**, not a live cat. That is why the history is dominated by `Fighting`.
- **The digital twin is statistical** (counts, active hours, label mix, loudness, baseline comparison). There is no generative model.
- **The Jetson Orin Nano has not been set up yet.** The server ran on the MacBook.
