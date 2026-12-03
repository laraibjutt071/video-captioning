"""Gradio demo: upload a video, see sampled frames, get the generated caption."""
import gradio as gr
import numpy as np
import torch
from PIL import Image

from src.dataset import load_video_frames
from src.inference import caption_video, extract_features, load_backbone, load_model
from src.utils import get_device, load_config

CFG = load_config("configs/config.yaml")
DEVICE = get_device(CFG["device"])
CHECKPOINT = "checkpoints/best_model.pth"

_cache = {}


def _get_models():
    if "model" not in _cache:
        model, tokenizer, cfg = load_model(CHECKPOINT, DEVICE)
        backbone, tfm = load_backbone(cfg["encoder"]["backbone"], DEVICE)
        _cache.update(model=model, tokenizer=tokenizer, cfg=cfg, backbone=backbone, tfm=tfm)
    return _cache["model"], _cache["tokenizer"], _cache["cfg"], _cache["backbone"], _cache["tfm"]


def predict(video_path, beam_size):
    if video_path is None:
        return [], "Please upload a video."

    try:
        model, tokenizer, cfg, backbone, tfm = _get_models()
    except FileNotFoundError:
        return [], (f"No checkpoint found at '{CHECKPOINT}'. Train a model first with "
                    f"`python -m src.train`.")

    frames = load_video_frames(video_path, cfg["data"]["num_frames"], cfg["data"]["frame_size"])
    preview = [Image.fromarray(f) for f in frames[:: max(1, len(frames) // 8)]][:8]

    features = extract_features(
        video_path, backbone, tfm, DEVICE, cfg["data"]["num_frames"], cfg["data"]["frame_size"],
    ).unsqueeze(0)

    seqs = model.generate(
        features, tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id,
        max_len=cfg["inference"]["max_len"], beam_size=int(beam_size),
    )
    caption = tokenizer.decode(seqs[0], skip_special_tokens=True).strip()
    return preview, caption


with gr.Blocks(title="Video Captioning") as demo:
    gr.Markdown("# 🎬 Video Captioning\nUpload a short video clip to generate a natural-language caption.")
    with gr.Row():
        with gr.Column():
            video_input = gr.Video(label="Upload video (.mp4)")
            beam_size = gr.Slider(1, 5, value=3, step=1, label="Beam size")
            submit_btn = gr.Button("Generate Caption", variant="primary")
        with gr.Column():
            frame_gallery = gr.Gallery(label="Sampled Frames", columns=4, height=300)
            caption_output = gr.Textbox(label="Generated Caption", lines=2)

    submit_btn.click(predict, inputs=[video_input, beam_size], outputs=[frame_gallery, caption_output])

if __name__ == "__main__":
    demo.launch()
