"""Batch-analyze a folder of WAV files dumped from the XIAO SD card.

Outputs a CSV report. Flags interesting rows (WARNING / AGITATED / DISTRESS)
with a non-empty `flag` column so you can sort/filter in a spreadsheet.

Usage:
    python scripts/batch_analyze.py --dir /path/to/wav_dump --species dog
    python scripts/batch_analyze.py --dir ./samples --out report.csv

WAV files can be any sample rate / channel count — the analyzer auto-
resamples to 16kHz mono internally.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pet_emotion import PetAnalyzer

INTERESTING = {"WARNING", "AGITATED", "DISTRESS"}

CSV_COLUMNS = [
    "filename",
    "species",
    "verdict",
    "verdict_detail",
    "flag",
    "arousal",
    "has_voice_activity",
    "specific_label",
    "specific_confidence",
    "top_emotion",
    "top_emotion_score",
    "error",
]


def analyze_one(analyzer: PetAnalyzer, path: Path, species: str) -> dict:
    row = {k: "" for k in CSV_COLUMNS}
    row["filename"] = path.name
    row["species"] = species
    try:
        r = analyzer.analyze_file(str(path), species=species)
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"
        return row

    row["verdict"] = r.get("verdict", "")
    row["verdict_detail"] = r.get("verdict_detail") or ""
    row["arousal"] = f"{r.get('arousal', 0.0):.3f}"
    row["has_voice_activity"] = str(r.get("has_voice_activity", True))
    row["flag"] = r["verdict"] if r.get("verdict") in INTERESTING else ""

    if "dog_sound" in r:
        d = r["dog_sound"]
        row["specific_label"] = d["label"]
        row["specific_confidence"] = f"{d['confidence']:.3f}"
    elif "cat_emotion" in r:
        c = r["cat_emotion"]
        row["specific_label"] = c["label"]
        row["specific_confidence"] = f"{c['confidence']:.3f}"

    emotions = r.get("emotions", {})
    if emotions:
        top = max(emotions.items(), key=lambda kv: kv[1])
        row["top_emotion"] = top[0]
        row["top_emotion_score"] = f"{top[1]:.3f}"

    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="folder containing WAV files (searched recursively)")
    ap.add_argument("--species", choices=["dog", "cat"], required=True,
                    help="species hint for all files in the folder")
    ap.add_argument("--out", default="report.csv", help="output CSV path")
    ap.add_argument("--glob", default="**/*.wav", help="glob pattern relative to --dir (default: **/*.wav)")
    args = ap.parse_args()

    root = Path(args.dir).expanduser()
    if not root.is_dir():
        sys.exit(f"not a directory: {root}")

    files = sorted(root.glob(args.glob))
    if not files:
        sys.exit(f"no WAV files matched {root}/{args.glob}")

    print(f"found {len(files)} WAV files under {root}", file=sys.stderr)
    print("loading PetAnalyzer...", file=sys.stderr)
    analyzer = PetAnalyzer(weights_dir=str(Path(__file__).resolve().parents[1] / "weights"))
    print("ready.\n", file=sys.stderr)

    t0 = time.monotonic()
    rows = []
    flagged = 0
    for i, f in enumerate(files, 1):
        row = analyze_one(analyzer, f, args.species)
        rows.append(row)
        if row["flag"]:
            flagged += 1
        marker = f"[{row['flag']}]" if row["flag"] else ("[err]" if row["error"] else "")
        print(f"  {i:4d}/{len(files)}  {f.name:40s}  {row['verdict']:10s}  {marker}", file=sys.stderr)

    with open(args.out, "w", newline="") as out_f:
        w = csv.DictWriter(out_f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)

    dt = time.monotonic() - t0
    print(f"\nwrote {args.out}  ({len(rows)} rows, {flagged} flagged, {dt:.1f}s)", file=sys.stderr)


if __name__ == "__main__":
    main()
