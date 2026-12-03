"""Frame extraction, tokenization, and PyTorch Dataset/DataLoader for video captioning.

Design note: the visual backbone (ViT) is frozen (see configs/config.yaml ->
encoder.freeze). Rather than decoding + running the ViT forward pass on every
training step (expensive on a 4GB-VRAM GPU), frame features are extracted once
with `src/extract_features.py` and cached to `data/processed/features/<video_id>.pt`.
`VideoCaptionDataset` below simply loads those cached tensors. `sample_frames`
and `load_video_frames` are reused by both the feature-extraction script and
`inference.py` (which runs the backbone live on a single new video).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import GPT2TokenizerFast

from src.utils import clean_caption


def sample_frame_indices(total_frames: int, num_frames: int) -> list[int]:
    if total_frames <= 0:
        return [0] * num_frames
    if total_frames <= num_frames:
        idxs = list(range(total_frames))
        idxs += [total_frames - 1] * (num_frames - total_frames)
        return idxs
    return list(np.linspace(0, total_frames - 1, num_frames).astype(int))


def load_video_frames(video_path: str, num_frames: int, frame_size: int) -> np.ndarray:
    """Returns (num_frames, H, W, 3) uint8 RGB array uniformly sampled from the video."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = set(sample_frame_indices(total, num_frames))
    frames = {}
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in indices:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (frame_size, frame_size))
            frames[idx] = frame
        idx += 1
    cap.release()

    ordered_indices = sample_frame_indices(total, num_frames)
    out = []
    last = None
    for i in ordered_indices:
        if i in frames:
            last = frames[i]
        if last is None:
            last = np.zeros((frame_size, frame_size, 3), dtype=np.uint8)
        out.append(last)
    return np.stack(out, axis=0)


def get_tokenizer(name: str = "gpt2") -> GPT2TokenizerFast:
    tok = GPT2TokenizerFast.from_pretrained(name)
    tok.add_special_tokens({"bos_token": "<bos>", "eos_token": "<eos>", "pad_token": "<pad>"})
    return tok


class VideoCaptionDataset(Dataset):
    """Loads cached frame features + tokenizes captions for a given split."""

    def __init__(self, split_csv: str, features_dir: str, tokenizer: GPT2TokenizerFast,
                 max_caption_len: int = 30):
        self.df = pd.read_csv(split_csv)
        self.features_dir = Path(features_dir)
        self.tokenizer = tokenizer
        self.max_caption_len = max_caption_len

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        video_id = str(row["video_id"])
        caption = clean_caption(str(row["caption"]))

        feat_path = self.features_dir / f"{video_id}.pt"
        features = torch.load(feat_path, map_location="cpu", weights_only=True)  # (T, D)

        text = f"{self.tokenizer.bos_token} {caption} {self.tokenizer.eos_token}"
        enc = self.tokenizer(
            text, truncation=True, max_length=self.max_caption_len, padding="max_length",
        )
        # return_tensors="pt" is avoided: some transformers versions disable their
        # torch integration when torch is below their minimum pin, breaking that path.
        input_ids = torch.tensor(enc["input_ids"], dtype=torch.long)
        attention_mask = torch.tensor(enc["attention_mask"], dtype=torch.long)

        return {
            "video_id": video_id,
            "features": features,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "caption": caption,
        }


def collate_fn(batch: list[dict]) -> dict:
    features = torch.stack([b["features"] for b in batch])
    input_ids = torch.stack([b["input_ids"] for b in batch])
    attention_mask = torch.stack([b["attention_mask"] for b in batch])
    return {
        "video_id": [b["video_id"] for b in batch],
        "features": features,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "caption": [b["caption"] for b in batch],
    }


def make_dataloader(split_csv: str, features_dir: str, tokenizer, batch_size: int,
                     max_caption_len: int, num_workers: int = 4, shuffle: bool = True):
    from torch.utils.data import DataLoader

    ds = VideoCaptionDataset(split_csv, features_dir, tokenizer, max_caption_len)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        collate_fn=collate_fn, pin_memory=torch.cuda.is_available(),
    )
