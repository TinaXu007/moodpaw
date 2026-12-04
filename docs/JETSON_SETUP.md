# LifeTail AI on the Jetson Orin Nano

**Goal:** run the same LifeTail server on the Jetson that you ran on the Mac, then record the demo with the Jetson doing the processing:

XIAO mic → Wi-Fi → **Jetson** (inference + SQLite memory) → Telegram

The code needs no changes. All the work is setting up the board.

**Rough time:** 2–4 hours if nothing goes wrong. Step 1 is where things usually go wrong.

> **Why this is easier than it sounds:** LifeTail runs its models **on the CPU** (`PetAnalyzer(device="cpu")`). You don't need NVIDIA's special GPU builds of PyTorch. The normal `pip install torch` for ARM works. Using the GPU is an optional extra (step 9).

---

## What you need

- Jetson Orin Nano Developer Kit with its power supply
- A microSD card (64 GB or more) and a way to write it from the Mac (a card reader)
- For first boot: a monitor (DisplayPort), USB keyboard and mouse
- The Jetson on the **same Wi-Fi or router as the XIAO**. Use an Ethernet cable if you can.
- The Mac with this repo

---

## 1. Flash the Jetson (install its operating system), 1–2 h

"Flashing" means writing the Jetson's operating system (**JetPack**, which is Ubuntu plus NVIDIA drivers) onto the SD card.

1. **Check the firmware first.** Dev kits shipped with older firmware **cannot boot JetPack 6**. Insert no SD card, power on with a monitor attached, and watch the NVIDIA splash screen. It shows the firmware version.
   - **36.x or higher:** go to step 2.
   - **Older than 36 (for example 35.x), or a brand-new kit:** do NVIDIA's firmware update first. Write the **JetPack 5.1.3** SD image, boot it, let it update the firmware, then install the QSPI updater and reboot as the guide says. Follow it exactly:
     - <https://www.jetson-ai-lab.com/tutorials/initial-setup-jetson-orin-nano>
     - <https://docs.nvidia.com/jetson/orin-nano-devkit/user-guide/update_firmware.html>
2. Download the **JetPack 6.2.x SD card image** from NVIDIA's [getting-started page](https://developer.nvidia.com/embedded/learn/get-started-jetson-orin-nano-devkit). Write it to the card with Balena Etcher on the Mac.
3. Insert the card and boot. Complete the Ubuntu setup: user name, password, time zone, Wi-Fi.
4. In a terminal on the Jetson:

   ```bash
   cat /etc/nv_tegra_release         # should say R36 (= JetPack 6)
   python3 --version                 # JetPack 6 → Python 3.10
   hostname -I                       # the Jetson's IP address. Write it down.
   sudo apt update
   sudo apt install -y python3-venv python3-pip libsndfile1 openssh-server rsync
   ```

5. Optional, for best performance: `sudo nvpmodel -m 0`. This picks the highest power mode, which is "MAXN SUPER" on JetPack 6.2.

From here on you can work from the Mac over SSH: `ssh <user>@<jetson-ip>`.

> **Tip:** give the Jetson a fixed IP address in your router (DHCP reservation). Otherwise its IP can change, and the XIAO would lose it.

## 2. Copy the project from the Mac, 5 min

On the **Mac**, stop the Mac server first (Ctrl-C), then:

```bash
cd ~/Desktop/Hackathon/StarkHack
rsync -av --progress \
  --exclude 'pet-vocal-emotion/venv' --exclude '__pycache__' \
  --exclude '*.pptx' --exclude '*.mp4' --exclude '*.pdf' --exclude '*.png' --exclude 'Test Data' \
  ./ <user>@<jetson-ip>:~/StarkHack/
```

This copies:
- the code
- the model weights
- `telegram.env`
- `audio_clips/`
- the memory database `data/lifetail.db`

**Don't copy the Mac's `venv`.** It only works on macOS.

On the Jetson, protect the secrets file:

```bash
chmod 600 ~/StarkHack/telegram.env
```

### Copy the downloaded models too, to skip slow first-run downloads

```bash
ssh <user>@<jetson-ip> 'mkdir -p ~/.cache/huggingface/hub ~/.cache/torch/hub'
rsync -av ~/.cache/huggingface/hub/models--emotion2vec--emotion2vec_plus_base <user>@<jetson-ip>:~/.cache/huggingface/hub/
rsync -av ~/.cache/torch/hub/snakers4_silero-vad_master ~/.cache/torch/hub/trusted_list <user>@<jetson-ip>:~/.cache/torch/hub/
```

This is about 1 GB. If you skip it, the Jetson downloads the models itself the first time the server starts, which needs internet.

## 3. Python environment on the Jetson, 30–60 min

```bash
cd ~/StarkHack
python3 -m venv pet-vocal-emotion/venv
source pet-vocal-emotion/venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install torch torchaudio          # normal ARM (aarch64) build, CPU only, which is all LifeTail needs
pip install -r pet-vocal-emotion/requirements.txt
```

Check it:

```bash
python -c "import torch, funasr, soundfile, flask; print('torch', torch.__version__, 'ok')"
```

If a package fails to build, see **Troubleshooting**. `funasr` has the most dependencies.

## 4. Fix the audio file paths in the copied memory, 1 min

The database stores full file paths from the Mac (`/Users/tina/Desktop/Hackathon/StarkHack/...`). The 121 imported clips use these paths. Rewrite them to the Jetson's folder so `/audio` and replay can find the files:

```bash
cd ~/StarkHack
cp data/lifetail.db data/lifetail.db.bak
NEW="$HOME/StarkHack"
sqlite3 data/lifetail.db "
  UPDATE recordings   SET audio_path = replace(audio_path, '/Users/tina/Desktop/Hackathon/StarkHack', '$NEW');
  UPDATE observations SET audio_path = replace(audio_path, '/Users/tina/Desktop/Hackathon/StarkHack', '$NEW');
  SELECT count(*) FROM recordings WHERE audio_path LIKE '/Users/%';"   # should print 0
```

If you install `sqlite3` with `sudo apt install sqlite3`, this works as is.

**Alternative:** delete `data/` and run `python scripts/import_clips.py` on the Jetson. This rebuilds the history from the clips and runs every clip through the models on the Jetson itself. That also makes a good "it runs on the Jetson" log for the report.

## 5. Test, 5 min

```bash
source pet-vocal-emotion/venv/bin/activate
python -m unittest discover -s tests          # expect: Ran 21 tests ... OK
python server.py --no-telegram                # wait for "ready on 0.0.0.0:8000"
```

In a second SSH window on the Jetson:

```bash
curl http://127.0.0.1:8000/health
python scripts/replay_clips.py --count 1      # one real clip through the full pipeline on the Jetson
```

The replay prints the result, for example `pet_vocal` / `Fighting`. Time this call, because the report can then give **measured** Jetson inference time instead of a guess. The first call is slow while the models load.

Then stop it (Ctrl-C).

## 6. Point the XIAO at the Jetson, 10 min

In `~/Documents/Arduino/MoodPaw_audiosave/MoodPaw_audiosave.ino`, replace the Mac's IP (`192.168.1.144`, or `10.10.9.236` in the original sketch) with the **Jetson's IP** in all 3 places:
- `serverUrl`
- `host`
- the `Host:` header line

Flash the XIAO as before: `XIAO_ESP32S3`, `OPI PSRAM`. Watch the Serial Monitor for a successful upload.

## 7. Run it for real

> **Only one server may run the Telegram bot at a time.** If the Mac server is still running, Telegram returns `409 Conflict` and the bot stops answering. Stop the Mac server first.

```bash
cd ~/StarkHack && source pet-vocal-emotion/venv/bin/activate
python server.py
```

- Telegram receives *"LifeTail AI is online…"*.
- In the Mac's browser, open the live table at `http://<jetson-ip>:8000/events.html`.
- Send `/device` in Telegram. On the Jetson it also shows the **CPU temperature**, read from the Jetson's thermal sensors. The Mac can't show this, so it's visible proof the server runs on the Jetson.

### Optional: start automatically on boot

```bash
sudo tee /etc/systemd/system/lifetail.service >/dev/null <<EOF
[Unit]
Description=LifeTail AI server
After=network-online.target
Wants=network-online.target

[Service]
User=$USER
WorkingDirectory=$HOME/StarkHack
ExecStart=$HOME/StarkHack/pet-vocal-emotion/venv/bin/python server.py
Restart=on-failure

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable --now lifetail
journalctl -u lifetail -f          # live log
```

## 8. Shot list for the Jetson recording, about 3 min

The full Telegram demo is already recorded on the Mac. This video only needs to prove the **Jetson** does the work.

| # | Show | Proof |
|---|---|---|
| 1 | The Jetson, the XIAO, no laptop server running | Hardware |
| 2 | Terminal **on the Jetson** (or over SSH): `cat /etc/nv_tegra_release`, then `python server.py` → models load → `ready` | It's the Jetson |
| 3 | Play the cat-fight sound near the XIAO | Jetson log shows `[upload]` and the result |
| 4 | Telegram: the alert arrives, then ask *"How is my cat doing right now?"* | End to end through the Jetson |
| 5 | Telegram: `/device` | Jetson CPU temperature |
| 6 | Telegram: `/twin` or `/week` | The memory moved over with the database |
| 7 | Optional: `sudo reboot`, then the service comes back on its own and `/today` still answers | Persistent memory and running on boot |

## 9. Optional later: use the GPU

The models run fine on the CPU, so the GPU is optional.
1. Install NVIDIA's CUDA builds of `torch`/`torchaudio` for JetPack 6. They come from the Jetson AI Lab pip index or the NVIDIA forum's "PyTorch for Jetson" wheels; check the current index address there, because it has changed before. Install them **instead of** the PyPI ones.
2. Check that `python -c "import torch; print(torch.cuda.is_available())"` prints `True`.
3. Pass `device="cuda"` to `PetAnalyzer` in `server.py`.

Only claim GPU acceleration in the report if you actually measure it.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| Black screen / won't boot the JetPack 6 card | Firmware is too old. Do the firmware update in step 1.1 |
| `pip install` fails building a package | `sudo apt install -y build-essential python3-dev`, then retry. If it is a `funasr` dependency, install that package alone to see which one fails |
| `ERROR: ... is not a supported wheel` | Wrong Python version for that wheel. Use the system `python3` (3.10) venv |
| Server starts but the first upload takes a long time | Models load on first use. If the caches weren't copied, it's also downloading about 1 GB |
| Bot silent, log shows `409 Conflict` | Another server (the Mac) is still polling the same bot. Stop it |
| XIAO Serial Monitor: `Server connect failed` | Wrong IP in the sketch, a different network, or the Jetson's IP changed. Check `hostname -I` |
| `/audio` says it couldn't send the clip | The file path is wrong (redo step 4), or the clip was deleted as human speech |
| Killed / out of memory | Close the desktop apps, or switch to text mode with `sudo systemctl set-default multi-user.target`, then reboot |

## What to write in the report

- Fill in only what you actually measured on the Jetson:
  - the JetPack version
  - inference time per clip
  - CPU vs. GPU
  - CPU temperature under load
- If something wasn't done, such as the GPU or running on boot, say so.
