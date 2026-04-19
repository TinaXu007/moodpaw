# XIAO ESP32-S3 Sense firmware

Two sketches in this directory:

- **`xiao_wifi_stream/`** — **use this for the demo.** Captures 5s of PDM audio and HTTP POSTs it over wifi to the analyzer server. Documented in the repo root `DEMO.md` and the main README.
- **`xiao_mic_capture/`** — older serial-only variant. Captures 3s and streams it over USB when the host sends a trigger byte. Kept as a backup / bench-test tool when wifi isn't available.

The rest of this doc describes the serial variant.

---

Simple sketch that captures 3 seconds of 16kHz mono PCM16 from the onboard
PDM mic whenever the host sends any byte over USB serial.

## Flashing

Arduino IDE, ESP32 core **3.x**:

1. **Board:** `XIAO_ESP32S3`
2. **USB CDC On Boot:** Enabled
3. **PSRAM:** `OPI PSRAM` (important — Sense has 8MB OPI, using QSPI hangs)
4. **Partition Scheme:** Default
5. Open `xiao_mic_capture/xiao_mic_capture.ino`, Upload.
6. On first upload after a fresh board, hold **BOOT** while plugging in, or use Seeed's double-click-reset procedure.

Confirm it works with the serial monitor at 921600 baud — you should see `READY`.

## Protocol

| Direction | Bytes | Meaning |
|---|---|---|
| host → device | 1 byte (any value) | trigger capture |
| device → host | 96000 bytes | raw little-endian int16 PCM, 16kHz mono, 3 seconds |

No framing, no header. The host is expected to read exactly `16000 * 3 * 2` bytes after the trigger.

If I2S init fails the sketch prints `I2S_INIT_FAIL` and blinks the LED.

## Pin mapping

The XIAO ESP32-S3 **Sense** carrier board has a fixed PDM mic wired to:

- `PDM_CLK`  → GPIO **42**
- `PDM_DATA` → GPIO **41**

These are hard-coded in the sketch. If you port this to a different XIAO (no Sense carrier) you'll need an external I2S or PDM mic wired to pins of your choice.

## Host receiver

See `scripts/record_and_analyze.py` in the repo root — it opens the serial port, sends the trigger, reads 96000 bytes, and runs the full `PetAnalyzer` pipeline on the audio.
