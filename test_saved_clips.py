"""Smoke test: run PetAnalyzer over saved audio_clips/*.wav.

No server, no XIAO needed — just loads the model once and runs it against
whatever's already on disk. Prints a verdict per file and a console
"ALERT" line when should_alert() fires (a stand-in for Telegram).

Usage:
    source pet-vocal-emotion/venv/bin/activate
    python test_saved_clips.py                      # first 10 clips, species=dog
    python test_saved_clips.py --species cat
    python test_saved_clips.py --limit 0            # all clips
    python test_saved_clips.py --file path/to.wav   # single file
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

_HERE = Path(__file__).resolve().parent
_PVE = _HERE / "pet-vocal-emotion"
sys.path.insert(0, str(_PVE))

from pet_emotion.human_filter import HumanSpeechFilter
from pet_emotion.pipeline import PetAnalyzer
from pet_emotion.verdict import should_alert

HUMAN_SPEECH_THRESHOLD = 0.5


def analyze_one(analyzer: PetAnalyzer, hf: HumanSpeechFilter, wav_path: Path, species: str) -> dict:
    audio, sr = sf.read(str(wav_path), always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)

    speech_prob = hf.speech_probability(audio, sr)
    if speech_prob >= HUMAN_SPEECH_THRESHOLD:
        return {
            "file": wav_path.name,
            "species": species,
            "verdict": "HUMAN_SPEECH",
            "verdict_detail": f"rejected, speech_prob={speech_prob:.2f}",
            "speech_prob": round(speech_prob, 3),
        }

    result = analyzer.analyze_file(str(wav_path), species=species)
    sound = result["dog_sound"] if species == "dog" else result["cat_emotion"]
    raw_label = sound["label"]
    specific_label = raw_label.replace("dog_", "") if species == "dog" else raw_label
    return {
        "file": wav_path.name,
        "species": species,
        "verdict": result["verdict"],
        "verdict_detail": result["verdict_detail"],
        "arousal": round(float(result["arousal"]), 3),
        "specific_label": specific_label,
        "specific_display": raw_label,
        "specific_confidence": round(float(sound["confidence"]), 3),
        "speech_prob": round(speech_prob, 3),
    }


def print_event(event: dict) -> None:
    print(f"\n=== {event['file']} ===")
    print(f"  species : {event['species']}")
    print(f"  verdict : {event['verdict']}  ({event.get('verdict_detail') or '-'})")
    if "specific_label" in event:
        print(f"  specific: {event['specific_display']} ({event['specific_confidence']:.2f})")
        print(f"  arousal : {event['arousal']:.3f}")
    print(f"  speech_p: {event['speech_prob']:.3f}")
    if should_alert(event):
        emoji = "🚨" if event["species"] == "dog" else "😾"
        print(f"  {emoji} ALERT → would send Telegram: "
              f"{event['species']} {event['specific_label']} "
              f"({event['specific_confidence']:.2f}) — {event['verdict_detail']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", choices=["dog", "cat"], default="dog")
    ap.add_argument("--limit", type=int, default=10,
                    help="Max files to process (0 = all). Default 10 for a fast first pass.")
    ap.add_argument("--file", type=str, default=None, help="Single WAV path (overrides clip-dir scan)")
    ap.add_argument("--clip-dir", type=str, default=str(_HERE / "audio_clips"))
    args = ap.parse_args()

    print("loading PetAnalyzer (emotion2vec + cat M5 + dog MLP)...")
    analyzer = PetAnalyzer(weights_dir=str(_PVE / "weights"))
    print("loading Silero VAD (human-speech filter)...")
    hf = HumanSpeechFilter()
    print("models ready.\n")

    if args.file:
        files = [Path(args.file)]
    else:
        clip_dir = Path(args.clip_dir)
        files = sorted(clip_dir.glob("*.wav"))
        if args.limit > 0:
            files = files[: args.limit]

    if not files:
        print(f"no WAVs found in {args.clip_dir}")
        return 1

    print(f"running {len(files)} file(s) as species={args.species}")

    verdict_counts: dict[str, int] = {}
    alert_count = 0
    for wav in files:
        try:
            event = analyze_one(analyzer, hf, wav, args.species)
            print_event(event)
            verdict_counts[event["verdict"]] = verdict_counts.get(event["verdict"], 0) + 1
            if should_alert(event):
                alert_count += 1
        except Exception as e:
            print(f"\n=== {wav.name} ===\n  ERROR: {e}")
            verdict_counts["ERROR"] = verdict_counts.get("ERROR", 0) + 1

    print("\n--- summary ---")
    for v, n in sorted(verdict_counts.items(), key=lambda kv: -kv[1]):
        print(f"  {v:<14} {n}")
    print(f"  alerts would fire: {alert_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
