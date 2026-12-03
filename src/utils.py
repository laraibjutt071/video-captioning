"""Shared helpers: config loading, device selection, vocabulary, logging."""
import json
import logging
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_device(preference: str = "auto") -> torch.device:
    if preference == "cpu":
        return torch.device("cpu")
    if preference == "cuda" or preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_logger(name: str, log_dir: str = "logs") -> logging.Logger:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(name)s | %(levelname)s | %(message)s")

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(os.path.join(log_dir, f"{name}.log"))
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


class Vocabulary:
    """Simple word-level vocabulary with special tokens, built from training captions.

    Tokenization itself is delegated to a HuggingFace tokenizer (e.g. GPT-2 BPE) at the
    dataset level; this class is kept for reference/debug utilities and caption cleaning.
    """

    PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"

    def __init__(self):
        self.word2idx = {}
        self.idx2word = {}

    def build(self, captions: list[str], min_freq: int = 2):
        from collections import Counter

        counter = Counter()
        for cap in captions:
            counter.update(cap.lower().split())

        specials = [self.PAD, self.BOS, self.EOS, self.UNK]
        words = [w for w, c in counter.items() if c >= min_freq]
        vocab = specials + sorted(words)
        self.word2idx = {w: i for i, w in enumerate(vocab)}
        self.idx2word = {i: w for w, i in self.word2idx.items()}
        return self

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.word2idx, f)

    def load(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            self.word2idx = json.load(f)
        self.idx2word = {i: w for w, i in self.word2idx.items()}
        return self

    def __len__(self):
        return len(self.word2idx)


def clean_caption(text: str) -> str:
    import re

    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9' ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
