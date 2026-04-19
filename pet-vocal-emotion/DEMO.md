# Demo runbook

One-page reference for running the live demo. Read the "day before" steps first.

---

## 0. What you're demoing

A laptop receives 5s audio clips from a XIAO ESP32-S3 Sense over wifi, runs the
analyzer, and sends Telegram alerts to the owner's phone on WARNING / AGITATED
/ DISTRESS. The owner can also ask `/status` in Telegram to get a live
summary of the last 60 seconds.

During the demo you'll play cat/dog sounds from YouTube through a speaker near
the XIAO, and alerts should pop up on the phone within a few seconds.

---

## 1. Day before — setup on the demo laptop

```bash
cd pet-vocal-emotion
./setup.sh                     # installs python deps + pre-downloads emotion2vec (~300MB)
```

Copy the Telegram credentials file onto the laptop (AirDrop / USB; **do not**
commit it). Either location works:

- `pet-vocal-emotion/.env`, or
- one level up: `telegram.env` in the workspace root

Both are gitignored. Use `.env.example` as a template.

### Smoke test (no XIAO needed)

```bash
# terminal A
./run_server.sh

# terminal B
source venv/bin/activate
python scripts/demo_inject.py --once
```

Expected:
- Terminal A prints one line with `WARNING` or `AGITATED` (depending on which
  sample got randomly injected).
- Telegram notification arrives on the owner's phone.
- Sending `/status` to the bot replies with a summary.

If that works, the laptop is ready.

---

## 2. Flash the XIAO

`firmware/xiao_wifi_stream/xiao_wifi_stream.ino`, edit the three constants at
the top:

```cpp
static const char* WIFI_SSID     = "<venue_wifi_ssid>";
static const char* WIFI_PASSWORD = "<venue_wifi_password>";
static const char* SERVER_URL    = "http://<laptop-ip>:8000/analyze?species=dog";
```

The laptop IP is printed by `run_server.sh`. Venue wifi is 2.4 GHz only — the
XIAO does not support 5 GHz.

Arduino IDE flags (Tools menu):
- Board: `XIAO_ESP32S3`
- USB CDC On Boot: `Enabled`
- PSRAM: `OPI PSRAM`

After flashing, open the serial monitor at 921600. You should see:
```
wifi: connecting to ...
wifi: ok, IP=<some ip>
ready.
http: 200  {"verdict":"SILENT",...}
```

---

## 3. Demo day — order of operations

1. **Laptop + XIAO both join the venue wifi** (both on 2.4 GHz).
2. **Start the server** on the laptop:
   ```bash
   ./run_server.sh
   ```
   Wait for `ready.` and for the Telegram message `✅ Pet monitor server online`
   to land on the phone.
3. **Plug in / power the XIAO.** It will connect to wifi and start uploading.
   The server will print a line per capture; most will be `SILENT`.
4. **Open** `http://<laptop-ip>:8000/events.html` on the laptop in a browser.
   Optional, but nice — a live, auto-refreshing event table with color-coded
   rows. Good B-roll for the audience.
5. **Play sounds** from YouTube through a speaker pointed at the XIAO:
   - Dog growl video → expect `WARNING` + Telegram alert.
   - Dog barking video → expect `AGITATED`.
   - Cat purring / meowing → expect `CALM` or `DISTRESS` depending on clip.
6. **Query status** from the owner phone: send `/status` in the bot chat. Reply
   lists verdicts from the last 60 seconds + an overall mood.

---

## 4. Fallback if the XIAO is misbehaving

Keep the server running and run the injector in a second terminal:

```bash
source venv/bin/activate
python scripts/demo_inject.py --interval 15
```

Every 15 seconds it posts a rotating sample (bark / growl / grunt / cat) to the
server — Telegram alerts still fire, the HTML table still updates, and the demo
looks live even if the hardware path is down. 15s is > the 60s-per-verdict
cooldown would allow each verdict type to alert about once per minute; tune
interval with `--interval`.

---

## 5. Quick troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Server starts but no telegram alerts | env file not found | look for `loaded env from ...` in the server log; check filename + gitignore |
| Server says `telegram: disabled` | token or chat_id missing | fill both in `.env` / `telegram.env` |
| XIAO prints `wifi: FAILED` | wrong SSID / password, or 5 GHz network | use 2.4 GHz SSID, retype password |
| XIAO connects but `http: err` | laptop IP changed, or server not running, or firewall blocking 8000 | rerun `run_server.sh` for new IP, reflash; allow Python to accept incoming connections in macOS firewall |
| Verdicts always `SILENT` | speaker too far / too quiet | move the XIAO closer to the speaker; every capture logs `rms_db` — aim for > -40 |
| Alerts spam every capture | cooldown not working | check the clock is sane; cooldown is 60s per verdict type |
| `python3.11: command not found` | python 3.11 not installed | `brew install python@3.11` and re-run `./setup.sh` |

---

## 6. Soft-opening script (optional narration outline)

1. "Our device is a XIAO ESP32-S3 with a built-in mic. We're not doing emotion
   on the tiny chip — we send audio over wifi to a laptop that runs the
   analyzer, and push alerts to the owner's phone."
2. Play a calm cat sound → nothing alerts (good — shows the silent gate works).
3. Play a dog growl → phone buzzes with `🚨 WARNING — aggressive growl`.
4. Play excited barking → `🐕 AGITATED — alert bark`.
5. Open phone, send `/status` → bot replies with last-minute summary.
6. (Optional) Show the live event table in the browser for visual reinforcement.
