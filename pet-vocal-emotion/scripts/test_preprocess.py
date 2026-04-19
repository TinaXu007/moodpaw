"""Quick sanity test for preprocessing. Not part of the package API."""
import numpy as np
import soundfile as sf

from pet_emotion import PetAnalyzer, preprocess, detect_voice_activity


def test_clean_sample():
    audio, sr = sf.read("samples/dog_growl.wav", always_2d=True)
    mono = audio.mean(axis=1).astype(np.float32)
    pp = preprocess(mono, sr, trim_to_active=True)
    assert pp.has_voice_activity
    print(f"[clean growl] sr={sr} rms_db={pp.rms_db:.1f} active={pp.has_voice_activity} "
          f"trimmed_len={len(pp.audio)}/{len(mono)}")


def test_silence():
    sr = 16000
    silent = np.random.randn(sr * 3).astype(np.float32) * 1e-4
    pp = preprocess(silent, sr)
    assert not pp.has_voice_activity, f"silent should be rejected, got rms_db={pp.rms_db}"
    print(f"[silence] rms_db={pp.rms_db:.1f} active={pp.has_voice_activity}  OK")


def test_low_rumble_only():
    sr = 16000
    t = np.arange(sr * 2) / sr
    rumble = 0.3 * np.sin(2 * np.pi * 40 * t).astype(np.float32)
    pp = preprocess(rumble, sr)
    print(f"[40Hz rumble] before HP rms_db={20*np.log10(np.sqrt((rumble**2).mean())+1e-8):.1f}  "
          f"after rms_db={pp.rms_db:.1f}  active={pp.has_voice_activity}")


def test_analyze_array_with_silence():
    analyzer = PetAnalyzer(weights_dir="weights")
    sr = 16000
    silent = np.random.randn(sr * 3).astype(np.float32) * 1e-4
    r = analyzer.analyze_array(silent, sample_rate=sr, species="dog")
    print(f"[silent analyze] verdict={r['verdict']} detail={r.get('verdict_detail')}")
    assert r["verdict"] == "SILENT"


if __name__ == "__main__":
    test_clean_sample()
    test_silence()
    test_low_rumble_only()
    test_analyze_array_with_silence()
    print("\nall preprocess tests passed.")
