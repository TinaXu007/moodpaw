"""Demo fallback: send real recorded clips to the running server as if a sensor
uploaded them now. They are stored with source='replay' so they are always
distinguishable from live microphone data.

    python scripts/replay_clips.py --count 3 --interval 10
    python scripts/replay_clips.py --file "audio_clips/unknown_20260418_214550_685442.wav"
"""
import argparse
import random
import time
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def post(server: str, path: Path, token: str) -> str:
    req = urllib.request.Request(
        f"{server}/api/v1/audio/upload?wait=1", data=path.read_bytes(), method="POST",
        headers={"Content-Type": "audio/wav", "X-Device-Id": "replay", "X-Source": "replay",
                 "X-Recording-Id": f"replay_{uuid.uuid4().hex[:12]}", "X-Timestamp": str(time.time()),
                 **({"X-Device-Token": token} if token else {})})
    return urllib.request.urlopen(req, timeout=90).read().decode()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--clip-dir", default=str(ROOT / "audio_clips"))
    ap.add_argument("--file")
    ap.add_argument("--count", type=int, default=3)
    ap.add_argument("--interval", type=float, default=10)
    ap.add_argument("--token", default="")
    args = ap.parse_args()

    if args.file:
        files = [Path(args.file)]
    else:
        # Prefer clips the imported history already classified as cat vocalizations.
        pool = []
        db = ROOT / "data" / "lifetail.db"
        if db.exists():
            import sqlite3
            with sqlite3.connect(str(db)) as c:
                pool = [Path(r[0]) for r in c.execute(
                    "SELECT audio_path FROM observations WHERE kind='pet_vocal' AND source='import' "
                    "AND audio_path IS NOT NULL") if Path(r[0]).is_file()]
        if not pool:
            pool = [p for p in Path(args.clip_dir).glob("*.wav") if p.stat().st_size > 100_000]
        files = random.sample(pool, min(args.count, len(pool)))
    for i, f in enumerate(files):
        print(f"→ {f.name}\n  {post(args.server, f, args.token)}")
        if i < len(files) - 1:
            time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
