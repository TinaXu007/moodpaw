"""Backup demo tool: cycle through sample WAVs and POST them to the local server.

Use when the XIAO isn't cooperating — the server + Telegram pipeline still lights
up, so the demo visually works without live hardware.

Usage:
    # default: cycle samples/ every 6s, post to localhost:8000
    python scripts/demo_inject.py

    # custom server, interval, one-shot
    python scripts/demo_inject.py --server http://192.168.1.42:8000 --interval 10 --once

    # just one file (e.g., during a rehearsal):
    python scripts/demo_inject.py --file samples/dog_growl.wav

Tip: run alongside the server. Server's Telegram dedupes at 60s per-verdict, so
pick an interval >= 15s if you want each post to actually alert.
"""
import argparse
import random
import time
import urllib.error
import urllib.request
from pathlib import Path


SAMPLES_DEFAULT = [
    ("samples/dog_bark.wav",  "dog"),
    ("samples/dog_growl.wav", "dog"),
    ("samples/dog_grunt.wav", "dog"),
    ("samples/cat_happy.wav", "cat"),
]


def post_one(server: str, wav_path: Path, species: str) -> str:
    with open(wav_path, "rb") as f:
        body = f.read()
    url = f"{server.rstrip('/')}/analyze?species={species}"
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": "audio/wav"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.read().decode("utf-8", "replace")
    except urllib.error.URLError as e:
        return f"[error] {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--interval", type=float, default=6.0, help="seconds between posts")
    ap.add_argument("--once", action="store_true", help="post one and exit")
    ap.add_argument("--file", help="post this single WAV repeatedly")
    ap.add_argument("--species", default="dog", help="species for --file mode")
    ap.add_argument("--shuffle", action="store_true", help="randomize order")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    if args.file:
        path = Path(args.file)
        if not path.is_absolute():
            path = root / path
        items = [(path, args.species)]
    else:
        items = []
        for rel, sp in SAMPLES_DEFAULT:
            p = root / rel
            if p.exists():
                items.append((p, sp))
        if not items:
            raise SystemExit("no samples found")

    print(f"posting to {args.server}   {len(items)} sample(s) in rotation")
    i = 0
    while True:
        if args.shuffle:
            random.shuffle(items)
        wav, species = items[i % len(items)]
        t0 = time.time()
        reply = post_one(args.server, wav, species)
        dt = time.time() - t0
        stamp = time.strftime("%H:%M:%S")
        print(f"[{stamp}] {wav.name:20s} sp={species} ({dt:.2f}s)  -> {reply}")
        i += 1
        if args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
