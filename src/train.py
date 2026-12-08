import json, os, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from model import Captioner

MAX_LEN, BATCH, EPOCHS, LR, PATIENCE, REPEAT = 20, 32, 30, 3e-4, 5, 5
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using:", device)

itos = json.load(open("data/vocab.json"))
stoi = {w: i for i, w in enumerate(itos)}


class CapDataset(Dataset):
    def __init__(self, split, train):
        caps = json.load(open(f"data/captions_{split}.json"))
        self.vids = [v for v in caps if os.path.exists(f"data/feats/{v}.npy")]
        self.caps = {v: caps[v] for v in self.vids}
        self.feats = {v: np.load(f"data/feats/{v}.npy") for v in self.vids}
        self.train = train

    def __len__(self):
        return len(self.vids) * (REPEAT if self.train else 1)

    def __getitem__(self, i):
        v = self.vids[i % len(self.vids)]
        toks = random.choice(self.caps[v]) if self.train else self.caps[v][0]
        ids = [1] + [stoi.get(w, 3) for w in toks] + [2]
        ids += [0] * (MAX_LEN + 2 - len(ids))
        return torch.tensor(self.feats[v]), torch.tensor(ids)


train_ds, val_ds = CapDataset("train", True), CapDataset("val", False)
print("Train videos:", len(train_ds.vids), "| Val videos:", len(val_ds.vids))
train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
val_dl = DataLoader(val_ds, batch_size=BATCH)

model = Captioner(len(itos)).to(device)
opt = torch.optim.Adam(model.parameters(), lr=LR)
loss_fn = nn.CrossEntropyLoss(ignore_index=0)
os.makedirs("checkpoints", exist_ok=True)


def run(dl, train):
    model.train(train)
    total, n = 0.0, 0
    for feats, caps in dl:
        feats, caps = feats.to(device), caps.to(device)
        with torch.set_grad_enabled(train):
            logits = model(feats, caps)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), caps[:, 1:].reshape(-1))
        if train:
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
        total, n = total + loss.item(), n + 1
    return total / n


best, bad = 1e9, 0
sample_vid = val_ds.vids[0]
for epoch in range(1, EPOCHS + 1):
    tr, va = run(train_dl, True), run(val_dl, False)
    model.eval()
    f = torch.tensor(val_ds.feats[sample_vid]).unsqueeze(0).to(device)
    sample = " ".join(itos[i] for i in model.beam_search(f, beam=3))
    print(f"Epoch {epoch:02d} | train {tr:.3f} | val {va:.3f} | sample: {sample}")
    if va < best:
        best, bad = va, 0
        torch.save({"model": model.state_dict(), "vocab": itos}, "checkpoints/best.pt")
    else:
        bad += 1
        if bad >= PATIENCE:
            print("Early stopping.")
            break

print("Best val loss:", round(best, 3), "-> saved to checkpoints/best.pt")