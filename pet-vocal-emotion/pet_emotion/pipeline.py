import os
import tempfile
from pathlib import Path
from typing import Optional, Union

import numpy as np
import soundfile as sf
import torch

from .models import M5, DogMLP
from .verdict import arousal_score, fuse_verdict, DOG_MEANING
from .preprocess import preprocess as _preprocess

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

CAT_CLASSES = [
    "Happy", "Resting", "Angry", "Paining", "Mother Call",
    "Warning", "Hunting", "Fighting", "Defence", "Mating",
]
DOG_CLASSES = ["bark", "growl", "grunt"]
TARGET_SR = 16000


def _resample_linear(x: np.ndarray, src_sr: int, tgt_sr: int) -> np.ndarray:
    if src_sr == tgt_sr:
        return x
    n_src = x.shape[0]
    n_tgt = int(round(n_src * tgt_sr / src_sr))
    t_src = np.linspace(0, 1, n_src, endpoint=False)
    t_tgt = np.linspace(0, 1, n_tgt, endpoint=False)
    return np.interp(t_tgt, t_src, x).astype(np.float32)


def _to_mono_f32(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    return audio.astype(np.float32)


class PetAnalyzer:
    """Two-stage pet vocal emotion analyzer.

    Stage 1: emotion2vec produces a 768-d embedding + 9-emotion distribution.
    Stage 2: a cat M5 classifier OR a dog MLP head on the embedding.

    Usage:
        analyzer = PetAnalyzer()
        result = analyzer.analyze_file("dog.wav", species="dog")
        result = analyzer.analyze_array(audio_np, sample_rate=16000, species="dog")
    """

    def __init__(
        self,
        weights_dir: Union[str, Path] = "weights",
        emotion2vec_model: str = "iic/emotion2vec_plus_base",
        device: str = "cpu",
    ):
        self.device = device
        weights_dir = Path(weights_dir)

        from funasr import AutoModel
        self.emo = AutoModel(
            model=emotion2vec_model,
            hub="hf",
            disable_update=True,
        )

        cat_ckpt = torch.load(weights_dir / "cat_m5.pt", map_location=device, weights_only=False)
        self.cat_model = M5(
            kernel_sizes=tuple(cat_ckpt["kernel_sizes"]),
            filters=tuple(cat_ckpt["filters"]),
            strides=tuple(cat_ckpt["strides"]),
            num_classes=cat_ckpt["num_classes"],
        )
        self.cat_model.load_state_dict(cat_ckpt["state_dict"])
        self.cat_model.eval()
        self.cat_classes = cat_ckpt["classes"]

        dog_ckpt = torch.load(weights_dir / "dog_mlp.pt", map_location=device, weights_only=False)
        self.dog_mlp = DogMLP(in_dim=dog_ckpt["in_dim"], hidden=128, n_classes=len(dog_ckpt["classes"]))
        self.dog_mlp.load_state_dict(dog_ckpt["state_dict"])
        self.dog_mlp.eval()
        self.dog_classes = dog_ckpt["classes"]

    def _extract_features(self, wav_path: str):
        res = self.emo.generate(
            wav_path,
            granularity="utterance",
            extract_embedding=True,
        )[0]
        embedding = np.asarray(res["feats"], dtype=np.float32)
        emotions = dict(zip(res["labels"], [float(s) for s in res["scores"]]))
        return embedding, emotions

    def _cat_predict(self, wav_path: str):
        data, sr = sf.read(wav_path, always_2d=True)
        mono = _to_mono_f32(data)
        wav = torch.from_numpy(mono).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            logp = self.cat_model(wav)
        probs = torch.exp(logp).squeeze().cpu().numpy()
        idx = int(np.argmax(probs))
        return self.cat_classes[idx], float(probs[idx]), {c: float(p) for c, p in zip(self.cat_classes, probs)}

    def _dog_predict(self, embedding: np.ndarray):
        with torch.no_grad():
            logits = self.dog_mlp(torch.from_numpy(embedding).unsqueeze(0))
            probs = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()
        idx = int(np.argmax(probs))
        return self.dog_classes[idx], float(probs[idx]), {c: float(p) for c, p in zip(self.dog_classes, probs)}

    def analyze_file(self, wav_path: Union[str, Path], species: str = "auto") -> dict:
        wav_path = str(wav_path)
        embedding, emotions = self._extract_features(wav_path)
        arousal = arousal_score(list(emotions.keys()), list(emotions.values()))

        if species == "auto":
            species = "dog" if "dog" in Path(wav_path).name.lower() else "cat"

        result = {
            "species": species,
            "emotions": emotions,
            "arousal": arousal,
        }

        if species == "dog":
            label, conf, per_class = self._dog_predict(embedding)
            result["dog_sound"] = {
                "label": label,
                "meaning": DOG_MEANING[label.split("_")[-1] if "_" in label else label],
                "confidence": conf,
                "per_class": per_class,
            }
            verdict, detail = fuse_verdict("dog", dog_label=label.split("_")[-1] if "_" in label else label, arousal=arousal)
        else:
            label, conf, per_class = self._cat_predict(wav_path)
            result["cat_emotion"] = {
                "label": label,
                "confidence": conf,
                "per_class": per_class,
            }
            verdict, detail = fuse_verdict("cat", cat_label=label, arousal=arousal)

        result["verdict"] = verdict
        result["verdict_detail"] = detail
        return result

    def analyze_array(
        self,
        audio: np.ndarray,
        sample_rate: int,
        species: str = "auto",
        preprocess: bool = True,
        vad_threshold_db: float = -40.0,
    ) -> dict:
        """Analyze a raw audio array from a mic.

        If ``preprocess`` is True (default), runs high-pass + normalize + VAD.
        When no voice activity is detected, returns early with verdict="SILENT".
        Disable preprocess if you've already cleaned the audio upstream.
        """
        if preprocess:
            pp = _preprocess(
                audio, sample_rate,
                do_highpass=True,
                do_normalize=True,
                do_vad=True,
                vad_threshold_db=vad_threshold_db,
                trim_to_active=True,
            )
            if not pp.has_voice_activity:
                return {
                    "verdict": "SILENT",
                    "verdict_detail": f"no activity above {vad_threshold_db} dBFS",
                    "species": species if species != "auto" else None,
                    "arousal": 0.0,
                    "rms_db": pp.rms_db,
                    "has_voice_activity": False,
                    "emotions": {},
                }
            mono = pp.audio
        else:
            mono = _to_mono_f32(audio)
            peak = np.max(np.abs(mono)) + 1e-8
            mono = mono / peak * 0.95

        mono = _resample_linear(mono, sample_rate, TARGET_SR)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            sf.write(tmp_path, mono, TARGET_SR, subtype="PCM_16")
            species_resolved = species if species != "auto" else "dog"
            result = self.analyze_file(tmp_path, species=species_resolved)
            result["has_voice_activity"] = True
            return result
        finally:
            os.unlink(tmp_path)
