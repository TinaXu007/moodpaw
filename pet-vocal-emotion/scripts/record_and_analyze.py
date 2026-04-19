"""Record from XIAO ESP32-S3 Sense over USB serial and run the analyzer.

Firmware: firmware/xiao_mic_capture/xiao_mic_capture.ino
Protocol: send any byte -> device streams 96000 bytes of 16kHz mono PCM16.

Usage:
    python scripts/record_and_analyze.py --port /dev/cu.usbmodem1101 --species dog
    python scripts/record_and_analyze.py --port COM5 --species cat --save out.wav
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    sys.exit("pyserial missing. pip install pyserial")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pet_emotion import PetAnalyzer

SAMPLE_RATE = 16000
CAPTURE_SECONDS = 3
EXPECTED_BYTES = SAMPLE_RATE * CAPTURE_SECONDS * 2


def list_ports():
    ports = list(serial.tools.list_ports.comports())
    if not ports:
        print("no serial ports found.")
        return
    for p in ports:
        print(f"  {p.device}  ({p.description})")


def read_exact(ser: "serial.Serial", n: int, timeout_s: float = 10.0) -> bytes:
    deadline = time.monotonic() + timeout_s
    buf = bytearray()
    while len(buf) < n:
        remaining = n - len(buf)
        chunk = ser.read(remaining)
        if chunk:
            buf.extend(chunk)
        elif time.monotonic() > deadline:
            raise TimeoutError(f"got {len(buf)}/{n} bytes before timeout")
    return bytes(buf)


def wait_for_ready(ser: "serial.Serial", timeout_s: float = 6.0):
    """Drain boot-time noise and look for the 'READY' marker the sketch prints."""
    deadline = time.monotonic() + timeout_s
    line = b""
    while time.monotonic() < deadline:
        chunk = ser.read(64)
        if not chunk:
            continue
        line += chunk
        if b"READY" in line:
            return True
    return False


def capture_once(port: str, baud: int = 921600) -> np.ndarray:
    ser = serial.Serial(port, baudrate=baud, timeout=0.5)
    try:
        time.sleep(0.2)
        ser.reset_input_buffer()
        wait_for_ready(ser, timeout_s=3.0)

        ser.reset_input_buffer()
        ser.write(b"R")
        ser.flush()

        raw = read_exact(ser, EXPECTED_BYTES, timeout_s=CAPTURE_SECONDS + 5.0)
    finally:
        ser.close()

    pcm16 = np.frombuffer(raw, dtype="<i2")
    audio = pcm16.astype(np.float32) / 32768.0
    return audio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", help="serial device, e.g. /dev/cu.usbmodem1101 or COM5")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--species", choices=["dog", "cat", "auto"], default="auto")
    ap.add_argument("--save", help="optional WAV path to dump captured audio")
    ap.add_argument("--list", action="store_true", help="list available serial ports and exit")
    ap.add_argument("--no-preprocess", action="store_true",
                    help="bypass VAD/high-pass (useful if already cleaned)")
    args = ap.parse_args()

    if args.list or not args.port:
        list_ports()
        if not args.port:
            sys.exit("\nrerun with --port <device>")
        return

    print(f"capturing {CAPTURE_SECONDS}s from {args.port} ...")
    audio = capture_once(args.port, args.baud)
    print(f"got {len(audio)} samples, peak={np.max(np.abs(audio)):.3f}")

    if args.save:
        sf.write(args.save, audio, SAMPLE_RATE, subtype="PCM_16")
        print(f"saved {args.save}")

    print("loading PetAnalyzer (first run downloads emotion2vec ~300MB)...")
    analyzer = PetAnalyzer(weights_dir=str(Path(__file__).resolve().parents[1] / "weights"))
    result = analyzer.analyze_array(
        audio, sample_rate=SAMPLE_RATE,
        species=args.species if args.species != "auto" else "dog",
        preprocess=not args.no_preprocess,
    )

    print("\n---")
    print(f"verdict : {result['verdict']}" + (f" ({result['verdict_detail']})" if result.get("verdict_detail") else ""))
    if "rms_db" in result:
        print(f"rms_db  : {result['rms_db']:.1f}")
    if "arousal" in result:
        print(f"arousal : {result['arousal']:.2f}")
    if "dog_sound" in result:
        d = result["dog_sound"]
        print(f"dog     : {d['label']} ({d['meaning']}) conf={d['confidence']:.2f}")
    if "cat_emotion" in result:
        c = result["cat_emotion"]
        print(f"cat     : {c['label']} conf={c['confidence']:.2f}")


if __name__ == "__main__":
    main()
