"""Transfer-learning caption generator using a pretrained *video* captioning model
(TimeSformer vision encoder + GPT-2 decoder, fine-tuned end-to-end on MSR-VTT).

Unlike src/pretrained_caption.py (BLIP on a single frame), this model actually looks
at motion across the whole sampled clip, so it should do noticeably better on
MSVD-style action captions ("someone is dancing", "a boy does flips") that a
single-frame model structurally cannot capture.

Usage:
    python -m src.video_llm_caption --video path/to/clip.mp4
"""
import argparse

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoTokenizer, VisionEncoderDecoderModel

from src.dataset import load_video_frames
from src.utils import get_device, load_config

MODEL_NAME = "Neleac/timesformer-gpt2-video-captioning"
IMAGE_PROCESSOR_NAME = "MCG-NJU/videomae-base"
NUM_FRAMES = 8  # this checkpoint was fine-tuned on 8-frame clips

_cache = {}


def get_video_captioner(device: torch.device):
    if "model" not in _cache:
        _cache["model"] = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME).to(device).eval()
        _cache["image_processor"] = AutoImageProcessor.from_pretrained(IMAGE_PROCESSOR_NAME)
        _cache["tokenizer"] = AutoTokenizer.from_pretrained("gpt2")
    return _cache["model"], _cache["image_processor"], _cache["tokenizer"]


@torch.no_grad()
def caption_video(video_path: str, device: torch.device, frame_size: int = 224) -> str:
    model, image_processor, tokenizer = get_video_captioner(device)
    frames = load_video_frames(video_path, NUM_FRAMES, frame_size)
    pil_frames = [Image.fromarray(f) for f in frames]
    pixel_values = image_processor(pil_frames, return_tensors="pt").pixel_values.to(device)
    tokens = model.generate(pixel_values, max_length=30, num_beams=4, repetition_penalty=1.5,
                             no_repeat_ngram_size=2)
    return tokenizer.batch_decode(tokens, skip_special_tokens=True)[0].strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device(cfg["device"])
    caption = caption_video(args.video, device, cfg["data"]["frame_size"])
    print(f"Caption: {caption}")


if __name__ == "__main__":
    main()
