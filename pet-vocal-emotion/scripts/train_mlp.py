import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

CLASSES = ["dog_bark", "dog_growl", "dog_grunt"]
EMB_DIR = Path("embeddings")

def load_split(split):
    d = np.load(EMB_DIR / f"dog_{split}.npz", allow_pickle=True)
    return torch.from_numpy(d["X"]), torch.from_numpy(d["y"])

class MLP(nn.Module):
    def __init__(self, in_dim=768, hidden=128, n_classes=3, dropout=0.4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)

def per_class_acc(pred, y, n_classes):
    correct = [0] * n_classes
    total = [0] * n_classes
    for p, t in zip(pred.numpy(), y.numpy()):
        total[t] += 1
        if p == t:
            correct[t] += 1
    return correct, total

def main():
    torch.manual_seed(42)
    np.random.seed(42)

    Xtr, ytr = load_split("train")
    Xte, yte = load_split("test")
    print(f"train: {Xtr.shape}  test: {Xte.shape}")

    counts = np.bincount(ytr.numpy(), minlength=len(CLASSES))
    print(f"class counts (train): {dict(zip(CLASSES, counts.tolist()))}")
    weights = torch.tensor(counts.sum() / (len(CLASSES) * counts), dtype=torch.float32)
    print(f"class weights: {weights.tolist()}")

    model = MLP(in_dim=Xtr.shape[1], hidden=128, n_classes=len(CLASSES))
    optim = torch.optim.Adam(model.parameters(), lr=3e-4, weight_decay=1e-3)

    best = 0.0
    best_state = None
    for epoch in range(1, 81):
        model.train()
        perm = torch.randperm(len(Xtr))
        losses = []
        for i in range(0, len(Xtr), 16):
            idx = perm[i:i + 16]
            xb, yb = Xtr[idx], ytr[idx]
            logits = model(xb)
            loss = F.cross_entropy(logits, yb, weight=weights)
            optim.zero_grad()
            loss.backward()
            optim.step()
            losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            tr_pred = model(Xtr).argmax(dim=-1)
            te_pred = model(Xte).argmax(dim=-1)
            tr_acc = (tr_pred == ytr).float().mean().item()
            te_acc = (te_pred == yte).float().mean().item()
        pcc, pct = per_class_acc(te_pred, yte, len(CLASSES))
        per = "  ".join(f"{CLASSES[i][4:]}:{pcc[i]}/{pct[i]}" for i in range(len(CLASSES)))

        if epoch % 5 == 0 or epoch == 1:
            print(f"ep {epoch:2d}  loss={np.mean(losses):.3f}  train={tr_acc:.3f}  test={te_acc:.3f}   {per}")

        if te_acc > best:
            best = te_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    torch.save({
        "state_dict": best_state,
        "classes": CLASSES,
        "in_dim": Xtr.shape[1],
    }, "dog_mlp_best.pt")
    print(f"\nbest test: {best:.3f}  -> dog_mlp_best.pt")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_pred = model(Xte).argmax(dim=-1)
    conf = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    for p, t in zip(te_pred.numpy(), yte.numpy()):
        conf[t, p] += 1
    print("\nconfusion matrix (rows=true, cols=pred):")
    print(f"{'':>12}" + "".join(f"{c[4:]:>10}" for c in CLASSES))
    for i, c in enumerate(CLASSES):
        print(f"{c[4:]:>12}" + "".join(f"{v:>10}" for v in conf[i]))

if __name__ == "__main__":
    main()
