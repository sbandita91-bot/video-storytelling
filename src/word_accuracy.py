import json, os
import numpy as np
import torch
import torch.nn.functional as F
from model import Captioner

device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load("checkpoints/best.pt", map_location=device, weights_only=False)
itos = ckpt["vocab"]
stoi = {w: i for i, w in enumerate(itos)}
model = Captioner(len(itos)).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

caps = json.load(open("data/captions_test.json"))
correct = total = 0
nll = 0.0
with torch.no_grad():
    for v, refs in caps.items():
        p = f"data/feats/{v}.npy"
        if not os.path.exists(p):
            continue
        f = torch.tensor(np.load(p)).unsqueeze(0).to(device)
        for toks in refs:
            ids = [1] + [stoi.get(w, 3) for w in toks] + [2]
            x = torch.tensor(ids).unsqueeze(0).to(device)
            logits = model(f, x)[0]          # (L-1, vocab)
            target = x[0, 1:]
            correct += (logits.argmax(-1) == target).sum().item()
            total += target.numel()
            nll += F.cross_entropy(logits, target, reduction="sum").item()

print(f"Next-word accuracy: {correct / total:.3f}")
print(f"Perplexity: {np.exp(nll / total):.1f}")