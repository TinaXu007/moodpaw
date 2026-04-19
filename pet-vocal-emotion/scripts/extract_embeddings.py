import os
import numpy as np
from pathlib import Path
from funasr import AutoModel

CLASSES = ["dog_bark", "dog_growl", "dog_grunt"]
DATA_ROOT = Path("dog_dataset")
OUT_DIR = Path("embeddings")
OUT_DIR.mkdir(exist_ok=True)

def main():
    print("loading emotion2vec_plus_base...")
    model = AutoModel(model="iic/emotion2vec_plus_base", hub="hf", disable_update=True)

    for split in ["train", "test"]:
        feats = []
        labels = []
        paths = []
        for cls_idx, cls in enumerate(CLASSES):
            d = DATA_ROOT / f"{cls}_{split}"
            files = sorted(d.glob("*.wav"))
            print(f"\n[{split}/{cls}] {len(files)} files")
            for i, f in enumerate(files):
                try:
                    res = model.generate(
                        str(f),
                        granularity="utterance",
                        extract_embedding=True,
                    )
                    emb = np.asarray(res[0]["feats"], dtype=np.float32)
                    feats.append(emb)
                    labels.append(cls_idx)
                    paths.append(str(f))
                    print(f"  {i+1}/{len(files)} {f.name} emb={emb.shape}")
                except Exception as e:
                    print(f"  FAIL {f.name}: {e}")
        X = np.stack(feats)
        y = np.asarray(labels, dtype=np.int64)
        np.savez(OUT_DIR / f"dog_{split}.npz", X=X, y=y, paths=np.array(paths))
        print(f"\nsaved {split}: X={X.shape} y={y.shape}")

if __name__ == "__main__":
    main()
