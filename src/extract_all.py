import os, cv2, numpy as np, torch
import torchvision.models as models, torchvision.transforms as T
from PIL import Image
from tqdm import tqdm

VIDEO_DIR, OUT_DIR, N_FRAMES = "data/videos", "data/feats", 20
os.makedirs(OUT_DIR, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using:", device)

model = models.resnet50(weights="DEFAULT")
model.fc = torch.nn.Identity()
model.eval().to(device)
tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

for f in tqdm(sorted(os.listdir(VIDEO_DIR))):
    name = os.path.splitext(f)[0]
    out = os.path.join(OUT_DIR, name + ".npy")
    if os.path.exists(out):
        continue
    cap = cv2.VideoCapture(os.path.join(VIDEO_DIR, f))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 1:
        continue
    imgs = []
    for i in np.linspace(0, total - 1, N_FRAMES).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if ok:
            imgs.append(tf(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))))
    cap.release()
    if not imgs:
        continue
    while len(imgs) < N_FRAMES:          # pad short reads with the last frame
        imgs.append(imgs[-1])
    with torch.no_grad():
        feats = model(torch.stack(imgs).to(device)).cpu().numpy()   # (20, 2048)
    np.save(out, feats)

print("Done.")