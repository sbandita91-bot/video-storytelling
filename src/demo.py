"""Live demo: upload a video -> captions per segment -> story -> optional speech.

Uses the CNN (ResNet-50) + BiLSTM-attention captioner trained on MSVD.
Run from the project root:   streamlit run src/demo.py
"""
import json
import os
import tempfile

import cv2
import numpy as np
import streamlit as st
import torch
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image

from model import Captioner

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_FRAMES = 20      # frames sampled per segment (same as training)
MAX_SEGMENTS = 30  # cap so long videos stay fast on a CPU

st.set_page_config(page_title="Video Captioning Demo", page_icon="🎬", layout="wide")

TF = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


@st.cache_resource(show_spinner="Loading models...")
def load_models():
    resnet = models.resnet50(weights="DEFAULT")
    resnet.fc = torch.nn.Identity()
    resnet.eval().to(DEVICE)
    ckpt = torch.load(os.path.join(ROOT, "checkpoints", "best.pt"),
                      map_location=DEVICE, weights_only=False)
    itos = ckpt["vocab"]
    cap = Captioner(len(itos)).to(DEVICE)
    cap.load_state_dict(ckpt["model"])
    cap.eval()
    return resnet, cap, itos


@st.cache_data
def load_test_refs():
    path = os.path.join(ROOT, "data", "captions_test.json")
    if os.path.exists(path):
        refs = json.load(open(path))
        return {k: [" ".join(c) for c in v] for k, v in refs.items()}
    return {}


def mmss(sec):
    sec = int(sec)
    return f"{sec // 60:02d}:{sec % 60:02d}"


def segment_features(cap, start_f, end_f, resnet):
    """Sample N_FRAMES evenly inside [start_f, end_f) and return (1,N,2048) features + a thumbnail."""
    idxs = np.linspace(start_f, max(end_f - 1, start_f), N_FRAMES).astype(int)
    tensors, pil = [], []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if ok:
            im = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            pil.append(im)
            tensors.append(TF(im))
    if not tensors:
        return None, None
    while len(tensors) < N_FRAMES:
        tensors.append(tensors[-1])
    with torch.no_grad():
        feats = resnet(torch.stack(tensors).to(DEVICE)).unsqueeze(0)
    return feats, pil[len(pil) // 2]


def make_segments(total, fps, seg_seconds):
    seg_len = max(int(seg_seconds * fps), 1)
    if total <= int(seg_len * 1.5):                  # short clip: one segment
        return [(0, total)]
    starts = list(range(0, total, seg_len))
    segs = [(s, min(s + seg_len, total)) for s in starts]
    if len(segs) > 1 and (segs[-1][1] - segs[-1][0]) < 0.4 * seg_len:
        segs.pop()                                   # drop a tiny leftover piece
    if len(segs) > MAX_SEGMENTS:
        keep = np.linspace(0, len(segs) - 1, MAX_SEGMENTS).astype(int)
        segs = [segs[i] for i in keep]
    return segs


def build_story(captions):
    caps = []
    for c in captions:                               # drop consecutive repeats
        if not caps or c.lower() != caps[-1].lower():
            caps.append(c)
    if not caps:
        return ""
    if len(caps) == 1:
        return caps[0] + "."
    leads = ["The video begins with", "Then", "Next", "After that"]
    parts = []
    for i, c in enumerate(caps):
        text = c[0].lower() + c[1:]
        if i == len(caps) - 1:
            parts.append(f"Finally, {text}.")
        elif i == 0:
            parts.append(f"{leads[0]} {text}.")
        else:
            parts.append(f"{leads[min(i, len(leads) - 1)]}, {text}.")
    return " ".join(parts)


def make_audio(text):
    base = os.path.join(tempfile.gettempdir(), "story_audio")
    try:                                             # nicer voice, needs internet
        from gtts import gTTS
        gTTS(text).save(base + ".mp3")
        return base + ".mp3"
    except Exception:
        pass
    try:                                             # offline fallback
        import pyttsx3
        engine = pyttsx3.init()
        engine.save_to_file(text, base + ".wav")
        engine.runAndWait()
        return base + ".wav"
    except Exception:
        return None


# ------------------------------- UI -------------------------------
st.title("🎬 Video Captioning Demo")
st.caption("CNN (ResNet-50) + BiLSTM encoder with attention decoder, trained on MSVD.")

with st.sidebar:
    st.header("Settings")
    seg_seconds = st.slider("Segment length (seconds)", 4, 15, 8)
    beam = st.slider("Beam width", 1, 5, 3)
    speech = st.checkbox("Read the story aloud", value=True)
    st.markdown(f"**Device:** {DEVICE}")

upload = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])

if upload:
    st.video(upload)
    if st.button("Generate captions", type="primary"):
        suffix = os.path.splitext(upload.name)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(upload.getbuffer())
            path = tmp.name

        resnet, captioner, itos = load_models()
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < 1:
            cap.release()
            os.unlink(path)
            st.error("Could not read this video.")
            st.stop()

        segs = make_segments(total, fps, seg_seconds)
        st.write(f"Video length: {mmss(total / fps)} | segments: {len(segs)}")
        bar = st.progress(0.0)
        results = []
        for n, (s, e) in enumerate(segs):
            feats, thumb = segment_features(cap, s, e, resnet)
            if feats is not None:
                with torch.no_grad():
                    ids = captioner.beam_search(feats, beam=beam)
                text = " ".join(itos[i] for i in ids) or "a scene"
                results.append((s / fps, e / fps, thumb, text[0].upper() + text[1:]))
            bar.progress((n + 1) / len(segs))
        cap.release()
        os.unlink(path)

        st.subheader("Captions")
        for start, end, thumb, text in results:
            c1, c2 = st.columns([1, 3])
            c1.image(thumb, use_container_width=True)
            c2.markdown(f"**{mmss(start)} - {mmss(end)}**")
            c2.markdown(f"### {text}")

        story = build_story([r[3] for r in results])
        st.subheader("Story")
        st.success(story)

        if speech and story:
            audio = make_audio(story)
            if audio:
                st.audio(open(audio, "rb").read())
            else:
                st.warning("Speech is not available. Install gTTS or pyttsx3.")

        refs = load_test_refs().get(os.path.splitext(upload.name)[0])
        if refs:
            with st.expander("Human captions for this video (test set)"):
                for r in refs[:5]:
                    st.write("- " + r)
else:
    st.info("Upload a short video (cooking, animals, music, sports work best).")