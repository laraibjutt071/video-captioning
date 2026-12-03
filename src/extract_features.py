"""Pre-extract frozen ViT frame features for every video, cached to data/processed/features/.

Run once after preprocessing annotations:
    python -m src.extract_features --config configs/config.yaml
"""
import argparse
from pathlib import Path

import timm
import torch
from tqdm import tqdm

from src.dataset import load_video_frames
from src.utils import get_device, get_logger, load_config


def build_backbone(name: str, device: torch.device):
    model = timm.create_model(name, pretrained=True, num_classes=0)  # CLS/pooled embedding
    model.eval().to(device)
    cfg = timm.data.resolve_data_config({}, model=model)
    tfm = timm.data.create_transform(**cfg)
    return model, tfm


@torch.no_grad()
def extract_for_video(video_path: str, model, tfm, device, num_frames: int, frame_size: int):
    frames = load_video_frames(video_path, num_frames, frame_size)  # (T,H,W,3) uint8
    from PIL import Image  # timm transform expects PIL images

    pil_frames = [Image.fromarray(f) for f in frames]
    batch = torch.stack([tfm(p) for p in pil_frames]).to(device)  # (T,3,H,W)
    feats = model(batch)  # (T, D)
    return feats.cpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = get_logger("extract_features", cfg["paths"]["log_dir"])
    device = get_device(cfg["device"])
    logger.info(f"Using device: {device}")

    model, tfm = build_backbone(cfg["encoder"]["backbone"], device)

    import pandas as pd

    ann = pd.read_csv(cfg["paths"]["annotations_file"])
    video_ids = ann["video_id"].unique().tolist()

    out_dir = Path(cfg["paths"]["features_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    videos_dir = Path(cfg["paths"]["videos_dir"])

    done, skipped, failed = 0, 0, 0
    for vid in tqdm(video_ids, desc="Extracting features"):
        out_path = out_dir / f"{vid}.pt"
        if out_path.exists():
            skipped += 1
            continue
        video_path = None
        for ext in (".avi", ".mp4", ".mkv", ".webm"):
            candidate = videos_dir / f"{vid}{ext}"
            if candidate.exists():
                video_path = candidate
                break
        if video_path is None:
            logger.warning(f"Missing video file for id={vid}")
            failed += 1
            continue
        try:
            feats = extract_for_video(
                str(video_path), model, tfm, device,
                cfg["data"]["num_frames"], cfg["data"]["frame_size"],
            )
            torch.save(feats, out_path)
            done += 1
        except Exception as e:
            logger.error(f"Failed on {vid}: {e}")
            failed += 1

    logger.info(f"Done={done} Skipped(existing)={skipped} Failed={failed}")


if __name__ == "__main__":
    main()
