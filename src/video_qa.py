"""Video Question Answering: ask a free-form question about people/objects/actions
in a video using a pretrained BLIP-VQA model.

The question is answered against several sampled frames (not just one), and the
most frequent answer is kept — this makes the result more robust to a single
non-representative frame (e.g. a frame where the object in question is occluded).

Usage:
    python -m src.video_qa --video path/to/clip.mp4 --question "What is the man holding?"
"""
import argparse
from collections import Counter

import torch
from PIL import Image
from transformers import BlipForQuestionAnswering, BlipProcessor

from src.dataset import load_video_frames
from src.utils import get_device, load_config

MODEL_NAME = "Salesforce/blip-vqa-base"

_cache = {}


def get_vqa_model(device: torch.device):
    if "model" not in _cache:
        _cache["processor"] = BlipProcessor.from_pretrained(MODEL_NAME)
        _cache["model"] = BlipForQuestionAnswering.from_pretrained(MODEL_NAME).to(device).eval()
    return _cache["model"], _cache["processor"]


@torch.no_grad()
def answer_frame(frame, question: str, device: torch.device) -> str:
    model, processor = get_vqa_model(device)
    image = Image.fromarray(frame)
    inputs = processor(images=image, text=question, return_tensors="pt").to(device)
    out = model.generate(**inputs, max_new_tokens=20)
    return processor.decode(out[0], skip_special_tokens=True).strip()


def answer_video(video_path: str, question: str, device: torch.device,
                  num_frames: int = 20, frame_size: int = 224, num_samples: int = 5) -> dict:
    """Answers `question` against `num_samples` frames spread across the clip.

    Returns {"answer": most common answer, "per_frame": [(frame_index, answer), ...]}
    so callers (e.g. the UI) can show agreement/confidence if useful.
    """
    frames = load_video_frames(video_path, num_frames, frame_size)
    step = max(1, len(frames) // num_samples)
    idxs = list(range(0, len(frames), step))[:num_samples]

    per_frame = [(i, answer_frame(frames[i], question, device)) for i in idxs]
    counts = Counter(a for _, a in per_frame)
    best_answer, _ = counts.most_common(1)[0]
    return {"answer": best_answer, "per_frame": per_frame}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device(cfg["device"])
    result = answer_video(args.video, args.question, device, cfg["data"]["num_frames"], cfg["data"]["frame_size"])

    print(f"Answer: {result['answer']}")
    print("Per-frame answers:", result["per_frame"])


if __name__ == "__main__":
    main()
