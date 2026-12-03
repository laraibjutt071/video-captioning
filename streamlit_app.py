"""Streamlit demo: upload a video, see sampled frames, get the generated caption.

Run locally with:
    streamlit run streamlit_app.py
"""
import tempfile
import urllib.request
from pathlib import Path

import streamlit as st
from PIL import Image

from src.dataset import load_video_frames
from src.inference import extract_features, load_backbone, load_model
from src.utils import get_device, load_config

st.set_page_config(page_title="Video Captioning", page_icon="🎬", layout="centered")

CHECKPOINT = "checkpoints/best_model.pth"
# The checkpoint (~190MB) is too large for a normal GitHub push, so it's hosted as a
# GitHub Release asset instead and downloaded once into the (ephemeral) container.
CHECKPOINT_URL = "https://github.com/laraibjutt071/video-captioning/releases/download/v1.0/best_model.pth"


def ensure_checkpoint():
    path = Path(CHECKPOINT)
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with st.spinner("Downloading model checkpoint (first run only)..."):
        urllib.request.urlretrieve(CHECKPOINT_URL, path)


@st.cache_resource(show_spinner="Loading model...")
def get_models():
    cfg = load_config("configs/config.yaml")
    device = get_device(cfg["device"])
    model, tokenizer, cfg = load_model(CHECKPOINT, device)
    backbone, tfm = load_backbone(cfg["encoder"]["backbone"], device)
    return model, tokenizer, cfg, backbone, tfm, device


st.title("🎬 Video Captioning")
st.write("Upload a short video clip to generate a natural-language caption.")

ensure_checkpoint()

beam_size = st.slider("Beam size", min_value=1, max_value=5, value=3)
uploaded = st.file_uploader("Upload video", type=["mp4", "avi", "mov", "mkv"])

if uploaded is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as tmp:
        tmp.write(uploaded.read())
        video_path = tmp.name

    st.video(uploaded)

    with st.spinner("Generating caption..."):
        model, tokenizer, cfg, backbone, tfm, device = get_models()

        frames = load_video_frames(video_path, cfg["data"]["num_frames"], cfg["data"]["frame_size"])
        preview = [Image.fromarray(f) for f in frames[:: max(1, len(frames) // 8)]][:8]

        features = extract_features(
            video_path, backbone, tfm, device, cfg["data"]["num_frames"], cfg["data"]["frame_size"],
        ).unsqueeze(0)

        seqs = model.generate(
            features, tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id,
            max_len=cfg["inference"]["max_len"], beam_size=int(beam_size),
        )
        caption = tokenizer.decode(seqs[0], skip_special_tokens=True).strip()

    st.subheader("Sampled frames")
    st.image(preview, width=120)

    st.subheader("Generated caption")
    st.success(caption)

    Path(video_path).unlink(missing_ok=True)
