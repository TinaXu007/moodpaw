"""Quick end-to-end demo. Run:  python demo.py
Prints the verdict for each WAV in samples/.
"""
import json
from pathlib import Path

from pet_emotion import PetAnalyzer

SAMPLES = [
    ("samples/dog_bark.wav", "dog"),
    ("samples/dog_growl.wav", "dog"),
    ("samples/dog_grunt.wav", "dog"),
    ("samples/cat_happy.wav", "cat"),
]


def main():
    print("loading models (first run downloads emotion2vec ~300MB)...")
    analyzer = PetAnalyzer(weights_dir="weights")
    print("ready.\n")

    for path, species in SAMPLES:
        if not Path(path).exists():
            print(f"skip {path} (not found)")
            continue
        r = analyzer.analyze_file(path, species=species)
        print(f"=== {Path(path).name} [{species}] ===")
        print(f"  verdict : {r['verdict']}" + (f" ({r['verdict_detail']})" if r['verdict_detail'] else ""))
        print(f"  arousal : {r['arousal']:.2f}")
        if "dog_sound" in r:
            d = r["dog_sound"]
            print(f"  dog     : {d['label']} ({d['meaning']}) conf={d['confidence']:.2f}")
        if "cat_emotion" in r:
            c = r["cat_emotion"]
            print(f"  cat     : {c['label']} conf={c['confidence']:.2f}")
        print()


if __name__ == "__main__":
    main()
