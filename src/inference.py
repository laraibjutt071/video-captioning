"""CLI: generate a caption for any new .mp4/.avi video using a trained checkpoint.

Usage:
    python -m src.inference --video path/to/clip.mp4 --checkpoint checkpoints/best_model.pth
"""
import argparse

import timm
import torch
from PIL import Image

from src.dataset import get_tokenizer, load_video_frames
from src.model import VideoCaptioningModel
from src.utils import get_device, load_config


def load_model(checkpoint_path: str, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    tokenizer = get_tokenizer(cfg["decoder"]["tokenizer"])
    model = VideoCaptioningModel(ckpt["vocab_size"], cfg["encoder"], cfg["decoder"],
                                  tokenizer.pad_token_id).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, tokenizer, cfg


def load_backbone(name: str, device: torch.device):
    backbone = timm.create_model(name, pretrained=True, num_classes=0).eval().to(device)
    data_cfg = timm.data.resolve_data_config({}, model=backbone)
    tfm = timm.data.create_transform(**data_cfg)
    return backbone, tfm


@torch.no_grad()
def extract_features(video_path: str, backbone, tfm, device, num_frames: int, frame_size: int):
    frames = load_video_frames(video_path, num_frames, frame_size)
    pil_frames = [Image.fromarray(f) for f in frames]
    batch = torch.stack([tfm(p) for p in pil_frames]).to(device)
    return backbone(batch)  # (T, D)


def caption_video(video_path: str, checkpoint_path: str, device: torch.device,
                   beam_size: int = 3, max_len: int = 30) -> str:
    model, tokenizer, cfg = load_model(checkpoint_path, device)
    backbone, tfm = load_backbone(cfg["encoder"]["backbone"], device)
    features = extract_features(
        video_path, backbone, tfm, device, cfg["data"]["num_frames"], cfg["data"]["frame_size"],
    ).unsqueeze(0)  # (1, T, D)

    seqs = model.generate(features, tokenizer.bos_token_id, tokenizer.eos_token_id,
                           tokenizer.pad_token_id, max_len=max_len, beam_size=beam_size)
    return tokenizer.decode(seqs[0], skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pth")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--beam-size", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device(cfg["device"])
    beam_size = args.beam_size or cfg["inference"]["beam_size"]

    caption = caption_video(args.video, args.checkpoint, device, beam_size, cfg["inference"]["max_len"])
    print(f"Caption: {caption}")


if __name__ == "__main__":
    main()
