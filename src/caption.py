import os, json
import torch
import re

def clean(text):
    # collapse repeated words: "kitchen kitchen" -> "kitchen"
    text = re.sub(r"\b(\w+)(\s+\1\b)+", r"\1", text, flags=re.IGNORECASE)
    return text.strip()
from PIL import Image
from tqdm import tqdm
from transformers import BlipProcessor, BlipForConditionalGeneration

OUT_DIR = "outputs"
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using:", device)

name = "Salesforce/blip-image-captioning-large"
processor = BlipProcessor.from_pretrained(name)
model = BlipForConditionalGeneration.from_pretrained(name).eval().to(device)

for video in tqdm(sorted(os.listdir(OUT_DIR))):
    folder = os.path.join(OUT_DIR, video)
    if not os.path.isdir(folder):
        continue
    frames = sorted(f for f in os.listdir(folder)
                    if f.startswith("frame_") and f.endswith(".jpg"))
    results = []
    for f in frames:
        img = Image.open(os.path.join(folder, f)).convert("RGB")
        inputs = processor(images=img, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inputs,max_new_tokens=30,num_beams=5,no_repeat_ngram_size=2,repetition_penalty=1.5,)

        results.append({"frame": f,
                        "caption": clean(processor.decode(out[0], skip_special_tokens=True))})
    with open(os.path.join(folder, "captions.json"), "w") as fp:
        json.dump(results, fp, indent=2)
    print(video, "->", [r["caption"] for r in results])