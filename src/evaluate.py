import json, os
import numpy as np
import torch
from model import Captioner
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.cider.cider import Cider

device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load("checkpoints/best.pt", map_location=device, weights_only=False)
itos = ckpt["vocab"]
model = Captioner(len(itos)).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

caps = json.load(open("data/captions_test.json"))
gts, res = {}, {}
for v, refs in caps.items():
    p = f"data/feats/{v}.npy"
    if not os.path.exists(p):
        continue
    f = torch.tensor(np.load(p)).unsqueeze(0).to(device)
    ids = model.beam_search(f, beam=3)
    res[v] = [" ".join(itos[i] for i in ids) or "a"]
    gts[v] = [" ".join(r) for r in refs]

print("Test videos scored:", len(res))
b, _ = Bleu(4).compute_score(gts, res)
r, _ = Rouge().compute_score(gts, res)
c, _ = Cider().compute_score(gts, res)
print(f"BLEU-1 {b[0]:.3f} | BLEU-2 {b[1]:.3f} | BLEU-3 {b[2]:.3f} | BLEU-4 {b[3]:.3f}")
print(f"ROUGE-L {r:.3f} | CIDEr {c:.3f}")

try:   # METEOR needs Java installed; skipped if it is missing
    from pycocoevalcap.meteor.meteor import Meteor
    m, _ = Meteor().compute_score(gts, res)
    print(f"METEOR {m:.3f}")
except Exception as e:
    print("METEOR skipped (needs Java):", str(e)[:80])

json.dump(res, open("outputs/test_predictions.json", "w"), indent=2)
print("\nExamples:")
for v in list(res)[:6]:
    print(v, "->", res[v][0], "| human:", gts[v][0])