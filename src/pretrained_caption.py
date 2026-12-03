"""Transfer-learning caption generator using a pretrained BLIP image-captioning model.

Our from-scratch decoder (src/model.py) was trained on only ~1,575 MSVD clips for a
handful of CPU epochs, so it gets the general subject/action right but misses detail.
BLIP ("Salesforce/blip-image-captioning-base") was pretrained on millions of real
image-caption pairs, so captioning the video's most representative sampled frame with
it gives noticeably more accurate, detailed captions without any further training here.

Usage:
    python -m src.pretrained_caption --video path/to/clip.mp4
"""
import argparse

import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor

from src.dataset import load_video_frames
from src.utils import get_device, load_config

MODEL_NAME = "Salesforce/blip-image-captioning-base"

_cache = {}


def get_blip(device: torch.device):
    if "model" not in _cache:
        processor = BlipProcessor.from_pretrained(MODEL_NAME)
        model = BlipForConditionalGeneration.from_pretrained(MODEL_NAME).to(device).eval()
        _cache["processor"] = processor
        _cache["model"] = model
    return _cache["model"], _cache["processor"]


@torch.no_grad()
def caption_frame(frame, device: torch.device, max_new_tokens: int = 30) -> str:
    model, processor = get_blip(device)
    image = Image.fromarray(frame)
    inputs = processor(images=image, return_tensors="pt").to(device)
    # Greedy decoding on this model is prone to degenerate loops (e.g. "tram tram
    # tram..."); beam search + repetition controls fix that.
    out = model.generate(
        **inputs, max_new_tokens=max_new_tokens, num_beams=4,
        repetition_penalty=1.5, no_repeat_ngram_size=3,
    )
    return processor.decode(out[0], skip_special_tokens=True).strip()


def caption_video(video_path: str, device: torch.device, num_frames: int = 20,
                   frame_size: int = 224) -> str:
    """Caption several sampled frames and keep the longest, most detailed one.

    A single frame can land on a non-representative moment (e.g. a glance at a
    mirror mid-bath), so this samples a handful of frames spread across the clip
    and keeps whichever caption is most descriptive (by length) as a simple,
    cheap proxy for "most informative".
    """
    frames = load_video_frames(video_path, num_frames, frame_size)
    candidate_idxs = sorted(set([len(frames) // 4, len(frames) // 2, (3 * len(frames)) // 4]))
    captions = [caption_frame(frames[i], device) for i in candidate_idxs]
    return max(captions, key=len)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device(cfg["device"])
    caption = caption_video(args.video, device, cfg["data"]["num_frames"], cfg["data"]["frame_size"])
    print(f"Caption: {caption}")


if __name__ == "__main__":
    main()
