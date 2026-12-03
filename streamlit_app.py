"""Streamlit demo: upload a video, see sampled frames, get the generated caption.

Run locally with:
    streamlit run streamlit_app.py
"""
import tempfile
import time
import urllib.request
from pathlib import Path

import streamlit as st
from PIL import Image

from src.dataset import load_video_frames
from src.inference import extract_features, load_backbone, load_model
from src.utils import get_device, load_config
from src.video_llm_caption import caption_video as video_model_caption

st.set_page_config(
    page_title="Video Captioning AI",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

CHECKPOINT = "checkpoints/best_model.pth"
# The checkpoint (~190MB) is too large for a normal GitHub push, so it's hosted as a
# GitHub Release asset instead and downloaded once into the (ephemeral) container.
CHECKPOINT_URL = "https://github.com/laraibjutt071/video-captioning/releases/download/v1.0/best_model.pth"

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp { background: #0e1117; }

    .hero {
        background: linear-gradient(135deg, #6a11cb 0%, #2575fc 100%);
        padding: 2.2rem 2rem;
        border-radius: 18px;
        margin-bottom: 1.6rem;
        box-shadow: 0 8px 24px rgba(37, 117, 252, 0.25);
    }
    .hero h1 {
        color: #ffffff;
        font-size: 2.1rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero p {
        color: rgba(255,255,255,0.88);
        font-size: 1.02rem;
        margin: 0.4rem 0 0 0;
    }

    .metric-card {
        background: #1a1d29;
        border: 1px solid #2a2e3f;
        border-radius: 14px;
        padding: 1rem 1.2rem;
        text-align: center;
    }
    .metric-card .value {
        font-size: 1.6rem;
        font-weight: 800;
        color: #6ea8fe;
    }
    .metric-card .label {
        font-size: 0.78rem;
        color: #9aa0ad;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-top: 0.2rem;
    }

    .caption-box {
        background: linear-gradient(135deg, #1a1d29 0%, #212637 100%);
        border: 1px solid #2f3447;
        border-left: 5px solid #2575fc;
        border-radius: 14px;
        padding: 1.4rem 1.6rem;
        margin-top: 0.6rem;
    }
    .caption-box.secondary {
        border-left: 5px solid #6b7280;
        opacity: 0.92;
    }
    .caption-box .tag {
        color: #6ea8fe;
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.4rem;
    }
    .caption-box.secondary .tag { color: #9aa0ad; }
    .caption-box .text {
        color: #f1f3f6;
        font-size: 1.35rem;
        font-weight: 600;
        line-height: 1.4;
    }
    .caption-box.secondary .text { font-size: 1.1rem; font-weight: 500; }

    .footer {
        text-align: center;
        color: #6b7280;
        font-size: 0.82rem;
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid #2a2e3f;
    }

    section[data-testid="stFileUploaderDropzone"] {
        border-radius: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def ensure_checkpoint():
    path = Path(CHECKPOINT)
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with st.spinner("Downloading model checkpoint (first run only)..."):
        urllib.request.urlretrieve(CHECKPOINT_URL, path)


@st.cache_resource(show_spinner="Loading our custom MSVD model...")
def get_custom_model():
    cfg = load_config("configs/config.yaml")
    device = get_device(cfg["device"])
    model, tokenizer, cfg = load_model(CHECKPOINT, device)
    backbone, tfm = load_backbone(cfg["encoder"]["backbone"], device)
    return model, tokenizer, cfg, backbone, tfm, device


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    show_comparison = st.checkbox(
        "Also show our custom MSVD model's caption",
        value=False,
        help="Loads a second, smaller model trained from scratch on MSVD, for comparison. "
             "Adds a one-time checkpoint download + extra load time.",
    )
    beam_size = st.slider("Custom-model beam size", min_value=1, max_value=5, value=3,
                           disabled=not show_comparison)

    st.markdown("---")
    st.markdown("### 🧠 About the models")
    st.markdown(
        """
        **Primary — pretrained video captioner**
        TimeSformer visual encoder + GPT-2 decoder, fine-tuned end-to-end on
        MSR-VTT (hundreds of thousands of video-caption pairs). Understands
        motion across frames, not just a single image.

        **Secondary (optional) — our own model**
        Frozen ViT encoder + Transformer temporal encoder + Transformer decoder,
        trained from scratch on 1,575 MSVD clips.
        Live-tested: BLEU-4 0.48, ROUGE-L 0.70.
        """
    )
    st.markdown("---")
    st.caption("Built with PyTorch · Streamlit · HuggingFace Transformers · timm")

# ----------------------------------------------------------------------------
# Hero header
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>🎬 AI Video Captioning</h1>
        <p>Upload a short video clip and watch a deep learning model describe what's happening — understanding motion across frames, not just a single picture.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

col_metrics = st.columns(4)
metric_values = [
    ("MSR-VTT", "Pretraining dataset"),
    ("Video", "Understands motion, not just frames"),
    ("1,575", "Our own model's training videos"),
    ("8-20", "Frames analyzed per clip"),
]
for col, (val, label) in zip(col_metrics, metric_values):
    col.markdown(
        f"""<div class="metric-card"><div class="value">{val}</div><div class="label">{label}</div></div>""",
        unsafe_allow_html=True,
    )

st.write("")

left, right = st.columns([1, 1.15], gap="large")

with left:
    st.markdown("#### 📤 Upload a video")
    uploaded = st.file_uploader(
        "Drop an .mp4, .avi, .mov or .mkv clip",
        type=["mp4", "avi", "mov", "mkv"],
        label_visibility="collapsed",
    )
    if uploaded is not None:
        st.video(uploaded)

with right:
    st.markdown("#### 🖼️ Sampled frames & caption")
    result_placeholder = st.empty()
    if uploaded is None:
        result_placeholder.info("Upload a video on the left to see results here.")

if uploaded is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as tmp:
        tmp.write(uploaded.read())
        video_path = tmp.name

    with right:
        with st.spinner("Analyzing motion across frames and generating caption..."):
            device = get_device(load_config()["device"])

            t0 = time.time()
            primary_caption = video_model_caption(video_path, device)
            primary_elapsed = time.time() - t0

            secondary_caption, secondary_elapsed = None, None
            if show_comparison:
                ensure_checkpoint()
                model, tokenizer, cfg, backbone, tfm, custom_device = get_custom_model()
                t1 = time.time()
                features = extract_features(
                    video_path, backbone, tfm, custom_device,
                    cfg["data"]["num_frames"], cfg["data"]["frame_size"],
                ).unsqueeze(0)
                seqs = model.generate(
                    features, tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id,
                    max_len=cfg["inference"]["max_len"], beam_size=int(beam_size),
                )
                secondary_caption = tokenizer.decode(seqs[0], skip_special_tokens=True).strip()
                secondary_elapsed = time.time() - t1

            frames = load_video_frames(video_path, 8, 224)
            preview = [Image.fromarray(f) for f in frames]

        with result_placeholder.container():
            st.image(preview, width=90)
            st.markdown(
                f"""
                <div class="caption-box">
                    <div class="tag">🏆 Video model (recommended)</div>
                    <div class="text">&ldquo;{primary_caption}&rdquo;</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(f"⏱️ {primary_elapsed:.1f}s")

            if secondary_caption is not None:
                st.markdown(
                    f"""
                    <div class="caption-box secondary">
                        <div class="tag">Our custom MSVD model</div>
                        <div class="text">&ldquo;{secondary_caption}&rdquo;</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.caption(f"⏱️ {secondary_elapsed:.1f}s · beam size {beam_size}")

    Path(video_path).unlink(missing_ok=True)

st.markdown(
    """
    <div class="footer">
        Video Captioning · Pretrained TimeSformer+GPT2 video captioner, with an optional from-scratch Transformer encoder-decoder trained on MSVD
    </div>
    """,
    unsafe_allow_html=True,
)
