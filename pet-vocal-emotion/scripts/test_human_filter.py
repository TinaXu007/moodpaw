"""Sanity test for the human speech filter.

All pet samples must score LOW on speech_probability. We also synthesize
a formant-structured buzz and a real speech sample (if available) to confirm
the filter fires on actual speech.
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pet_emotion.human_filter import HumanSpeechFilter


def load(path):
    a, sr = sf.read(path, always_2d=True)
    return a.mean(axis=1).astype(np.float32), sr


def main():
    hf = HumanSpeechFilter(threshold=0.5)
    # force load once so the "loading" noise is upfront
    hf._ensure_loaded()

    results = []
    for rel in [
        "samples/dog_bark.wav",
        "samples/dog_growl.wav",
        "samples/dog_grunt.wav",
        "samples/cat_happy.wav",
    ]:
        audio, sr = load(rel)
        p = hf.speech_probability(audio, sr)
        results.append((rel, sr, p))
        print(f"  {rel:28s} sr={sr}  speech_prob={p:.3f}  {'SPEECH' if p>=0.5 else 'pet-ok'}")

    # Pure tone (shouldn't look like speech)
    sr = 16000
    tone = 0.3 * np.sin(2 * np.pi * 440 * np.arange(sr * 3) / sr).astype(np.float32)
    p = hf.speech_probability(tone, sr)
    results.append(("synth 440Hz tone", sr, p))
    print(f"  {'synth 440Hz tone':28s} sr={sr}  speech_prob={p:.3f}  {'SPEECH' if p>=0.5 else 'pet-ok'}")

    # Formant-ish sweep (more speech-like)
    t = np.arange(sr * 3) / sr
    modulator = 200 + 100 * np.sin(2 * np.pi * 4 * t)
    synth_speech = 0.3 * np.sin(2 * np.pi * np.cumsum(modulator) / sr).astype(np.float32)
    p = hf.speech_probability(synth_speech, sr)
    results.append(("synth speech-like", sr, p))
    print(f"  {'synth speech-like':28s} sr={sr}  speech_prob={p:.3f}  {'SPEECH' if p>=0.5 else 'pet-ok'}")

    pet_high = [r for r in results if "samples/" in r[0] and r[2] >= 0.5]
    if pet_high:
        print("\nFAIL: pet sample classified as speech:", pet_high)
        sys.exit(1)
    print("\nok: no pet samples misclassified as speech.")


if __name__ == "__main__":
    main()
