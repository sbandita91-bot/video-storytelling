import json, os, re
from collections import Counter

DATA = "data"
SPLITS = {"train": "train_dataset_updated.json",
          "val": "val_dataset_updated.json",
          "test": "test_dataset_updated.json"}
VIDEO_DIR = "data/videos"
MIN_COUNT = 3     # keep words seen at least 3 times in train
MAX_LEN = 20      # max words per caption

def clean(s):
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()[:MAX_LEN]

data = {}
for split, fn in SPLITS.items():
    raw = json.load(open(os.path.join(DATA, fn), encoding="utf-8"))
    d = {}
    for path, caps in raw.items():
        vid = os.path.splitext(os.path.basename(path))[0]
        toks = [clean(c) for c in caps]
        d[vid] = [t for t in toks if t]
    data[split] = d
    print(split, ":", len(d), "videos,", sum(len(v) for v in d.values()), "captions")

# vocabulary from the train split only
counter = Counter(w for caps in data["train"].values() for c in caps for w in c)
itos = ["<pad>", "<start>", "<end>", "<unk>"] + sorted(w for w, n in counter.items() if n >= MIN_COUNT)
print("Vocabulary size:", len(itos))

json.dump(itos, open(os.path.join(DATA, "vocab.json"), "w"))
for split, d in data.items():
    json.dump(d, open(os.path.join(DATA, f"captions_{split}.json"), "w"))

# how many of these videos do you actually have?
have = {os.path.splitext(f)[0] for f in os.listdir(VIDEO_DIR)}
for split, d in data.items():
    print(split, "videos available locally:", sum(v in have for v in d), "of", len(d))