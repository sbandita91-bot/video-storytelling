import json

FILE = "data/test_dataset_updated.json"   # change this

with open(FILE, encoding="utf-8") as f:
    data = json.load(f)

print("Type:", type(data).__name__)
if isinstance(data, dict):
    print("Keys:", list(data.keys())[:10])
    for k in list(data.keys())[:3]:
        v = data[k]
        print("\n", k, "->", type(v).__name__)
        print(json.dumps(v if not isinstance(v, (list, dict)) else (v[:2] if isinstance(v, list) else dict(list(v.items())[:2])), indent=2)[:600])
elif isinstance(data, list):
    print("Items:", len(data))
    print(json.dumps(data[:2], indent=2)[:800])