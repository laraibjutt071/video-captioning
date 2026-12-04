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
# Styling — "midnight aurora" premium dark theme
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Sora:wght@600;700;800&family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .stApp {
        background:
            radial-gradient(circle at 15% 0%, rgba(139, 92, 246, 0.16) 0%, transparent 45%),
            radial-gradient(circle at 85% 15%, rgba(34, 211, 238, 0.12) 0%, transparent 45%),
            #06070b;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b0d14 0%, #080910 100%);
        border-right: 1px solid rgba(255,255,255,0.06);
    }

    /* ---------- Hero ---------- */
    .hero {
        position: relative;
        background: linear-gradient(135deg, rgba(139,92,246,0.18) 0%, rgba(34,211,238,0.14) 100%);
        border: 1px solid rgba(255,255,255,0.09);
        padding: 2.6rem 2.4rem;
        border-radius: 22px;
        margin-bottom: 1.8rem;
        box-shadow: 0 20px 60px -20px rgba(139, 92, 246, 0.35), inset 0 1px 0 rgba(255,255,255,0.06);
        backdrop-filter: blur(16px);
        overflow: hidden;
        animation: fadeIn 0.6s ease-out;
    }
    .hero::before {
        content: "";
        position: absolute;
        inset: -2px;
        border-radius: 22px;
        padding: 1px;
        background: linear-gradient(135deg, rgba(139,92,246,0.7), rgba(34,211,238,0.5), transparent 60%);
        -webkit-mask: linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0);
        -webkit-mask-composite: xor;
        mask-composite: exclude;
        pointer-events: none;
    }
    .eyebrow {
        display: inline-block;
        color: #c4b5fd;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        background: rgba(139, 92, 246, 0.14);
        border: 1px solid rgba(139, 92, 246, 0.35);
        padding: 0.3rem 0.75rem;
        border-radius: 999px;
        margin-bottom: 0.9rem;
    }
    .hero h1 {
        font-family: 'Sora', sans-serif;
        background: linear-gradient(100deg, #ffffff 20%, #c4b5fd 55%, #67e8f9 90%);
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
        font-size: 2.6rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -1px;
        line-height: 1.15;
    }
    .hero p {
        color: rgba(255,255,255,0.72);
        font-size: 1.05rem;
        margin: 0.7rem 0 0 0;
        max-width: 640px;
        line-height: 1.55;
    }

    /* ---------- Metric cards ---------- */
    .metric-card {
        background: rgba(255,255,255,0.035);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 1.1rem 1.2rem;
        text-align: center;
        backdrop-filter: blur(10px);
        transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
    }
    .metric-card:hover {
        transform: translateY(-4px);
        border-color: rgba(139, 92, 246, 0.45);
        box-shadow: 0 12px 30px -10px rgba(139, 92, 246, 0.35);
    }
    .metric-card .value {
        font-family: 'Sora', sans-serif;
        font-size: 1.5rem;
        font-weight: 700;
        background: linear-gradient(100deg, #c4b5fd, #67e8f9);
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
    }
    .metric-card .label {
        font-size: 0.74rem;
        color: #9099ab;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        margin-top: 0.3rem;
        font-weight: 500;
    }

    /* ---------- Caption cards ---------- */
    .caption-box {
        position: relative;
        background: linear-gradient(145deg, rgba(139,92,246,0.10) 0%, rgba(20,22,32,0.6) 60%);
        border: 1px solid rgba(139, 92, 246, 0.35);
        border-radius: 18px;
        padding: 1.6rem 1.8rem;
        margin-top: 0.7rem;
        box-shadow: 0 16px 40px -18px rgba(139, 92, 246, 0.4);
        backdrop-filter: blur(10px);
        animation: fadeIn 0.5s ease-out;
    }
    .caption-box.secondary {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.10);
        box-shadow: none;
    }
    .caption-box .tag {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        color: #d8b4fe;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-bottom: 0.6rem;
        background: rgba(139, 92, 246, 0.15);
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
    }
    .caption-box.secondary .tag { color: #9aa0ad; background: rgba(255,255,255,0.06); }
    .caption-box .text {
        font-family: 'Sora', sans-serif;
        color: #f5f3ff;
        font-size: 1.4rem;
        font-weight: 700;
        line-height: 1.45;
        letter-spacing: -0.2px;
    }
    .caption-box.secondary .text { font-size: 1.08rem; font-weight: 600; color: #e5e7eb; }

    /* ---------- Section headers ---------- */
    .section-label {
        font-family: 'Sora', sans-serif;
        font-weight: 700;
        font-size: 1.02rem;
        color: #f1f3f6;
        display: flex;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 0.6rem;
    }

    .footer {
        text-align: center;
        color: #6b7280;
        font-size: 0.82rem;
        margin-top: 2.8rem;
        padding-top: 1.2rem;
        border-top: 1px solid rgba(255,255,255,0.08);
    }

    section[data-testid="stFileUploaderDropzone"] {
        border-radius: 16px;
        border: 1.5px dashed rgba(139, 92, 246, 0.4) !important;
        background: rgba(139, 92, 246, 0.04) !important;
        transition: border-color 0.2s ease;
    }
    section[data-testid="stFileUploaderDropzone"]:hover {
        border-color: rgba(139, 92, 246, 0.8) !important;
    }

    div[data-testid="stImage"] img {
        border-radius: 10px;
        border: 1px solid rgba(255,255,255,0.08);
    }

    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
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
        <span class="eyebrow">✦ Transfer-learning powered</span>
        <h1>AI Video Captioning</h1>
        <p>Upload a short video clip and watch a deep learning model describe what's happening — understanding motion across frames, not just a single picture.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

col_metrics = st.columns(4)
metric_values = [
    ("🎞️ MSR-VTT", "Pretraining dataset"),
    ("🧠 Video-aware", "Understands motion, not just frames"),
    ("📼 1,575", "Our own model's training videos"),
    ("⚡ 8–20", "Frames analyzed per clip"),
]
for col, (val, label) in zip(col_metrics, metric_values):
    col.markdown(
        f"""<div class="metric-card"><div class="value">{val}</div><div class="label">{label}</div></div>""",
        unsafe_allow_html=True,
    )

st.write("")

left, right = st.columns([1, 1.15], gap="large")

with left:
    st.markdown('<div class="section-label">📤 Upload a video</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Drop an .mp4, .avi, .mov or .mkv clip",
        type=["mp4", "avi", "mov", "mkv"],
        label_visibility="collapsed",
    )
    if uploaded is not None:
        st.video(uploaded)

with right:
    st.markdown('<div class="section-label">🖼️ Sampled frames &amp; caption</div>', unsafe_allow_html=True)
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
