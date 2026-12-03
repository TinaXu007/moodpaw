"""Import previously recorded XIAO clips (audio_clips/*.wav) into LifeTail memory.

Each clip keeps its ORIGINAL recording time, parsed from the filename
(e.g. unknown_20260418_214550_685442.wav -> 2026-04-18 21:45:50), and is
marked source='import' so it never triggers alerts. Original files are
never modified or deleted.

    source pet-vocal-emotion/venv/bin/activate
    python scripts/import_clips.py               # all clips in audio_clips/
    python scripts/import_clips.py --limit 10
"""
import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pet-vocal-emotion"))

import soundfile as sf  # noqa: E402

from lifetail.config import Config  # noqa: E402
from lifetail.db import Database  # noqa: E402
from lifetail.worker import Pipeline  # noqa: E402

NAME_RE = re.compile(r"^(?P<dev>.+)_(?P<d>\d{8})_(?P<t>\d{6})_(?P<us>\d+)\.wav$")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-dir", default=str(ROOT / "audio_clips"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    cfg = Config()
    cfg.ensure_dirs()
    db = Database(cfg.db_path)
    db.ensure_pet(cfg.pet_id, cfg.pet_name, cfg.species)

    files = sorted(Path(args.clip_dir).glob("*.wav"))
    if args.limit:
        files = files[: args.limit]

    from pet_emotion.human_filter import HumanSpeechFilter
    from pet_emotion.pipeline import PetAnalyzer
    pipe = Pipeline(cfg, db, PetAnalyzer(weights_dir=str(ROOT / "pet-vocal-emotion" / "weights")),
                    HumanSpeechFilter())

    counts = {}
    for f in files:
        m = NAME_RE.match(f.name)
        if not m:
            print(f"skip (name has no timestamp): {f.name}")
            continue
        rid = f"import_{f.stem}"
        if db.recording_exists(rid):
            counts["already imported"] = counts.get("already imported", 0) + 1
            continue
        try:
            info = sf.info(str(f))
            dur, sr = info.duration, info.samplerate
        except Exception:  # noqa: BLE001
            dur, sr = 0.0, None
        if dur < 0.2:
            print(f"skip (empty/too short): {f.name}")
            counts["skipped empty"] = counts.get("skipped empty", 0) + 1
            continue
        ts = datetime.strptime(m["d"] + m["t"], "%Y%m%d%H%M%S").timestamp()
        device = "xiao_legacy"  # all April uploads came from the one XIAO (or test posts to it)
        db.touch_device(device, cfg.pet_id)
        db.add_recording(recording_id=rid, device_id=device, pet_id=cfg.pet_id, ts=ts, received_at=ts,
                         duration_s=round(dur, 2), sample_rate=sr, audio_path=str(f), source="import")
        obs = pipe.process(db.get_recording(rid), delete_rejected_audio=False)
        key = obs["kind"] + (f":{obs.get('model_label')}" if obs.get("model_label") else "")
        counts[key] = counts.get(key, 0) + 1
        print(f"{f.name}: {key} {obs.get('model_confidence') or ''}")

    print("\n--- import summary ---")
    for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {k:<28} {v}")
    print(f"db: {cfg.db_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
