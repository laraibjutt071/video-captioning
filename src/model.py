"""Spatial-Temporal Encoder + Transformer Decoder for video captioning.

Spatial features (per-frame ViT embeddings) are precomputed and cached (see
extract_features.py); this module only implements the temporal encoder that
fuses frames, and the autoregressive transformer decoder that generates text.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TemporalEncoder(nn.Module):
    """Fuses per-frame spatial embeddings into a temporally-aware memory sequence."""

    def __init__(self, embed_dim: int, d_model: int, num_layers: int, num_heads: int,
                 ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Linear(embed_dim, d_model) if embed_dim != d_model else nn.Identity()
        self.pos_enc = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=ff_dim,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, frame_features: torch.Tensor) -> torch.Tensor:
        """frame_features: (B, T, embed_dim) -> memory: (B, T, d_model)"""
        x = self.proj(frame_features)
        x = self.pos_enc(x)
        x = self.encoder(x)
        return self.norm(x)


class TransformerCaptionDecoder(nn.Module):
    """Autoregressive transformer decoder with cross-attention to video memory."""

    def __init__(self, vocab_size: int, d_model: int, num_layers: int, num_heads: int,
                 ff_dim: int, dropout: float = 0.1, pad_id: int = 0):
        super().__init__()
        self.d_model = d_model
        self.pad_id = pad_id
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_enc = PositionalEncoding(d_model)
        layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=ff_dim,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.output_proj = nn.Linear(d_model, vocab_size)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def causal_mask(size: int, device) -> torch.Tensor:
        return torch.triu(torch.ones(size, size, dtype=torch.bool, device=device), diagonal=1)

    def forward(self, input_ids: torch.Tensor, memory: torch.Tensor,
                tgt_key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """input_ids: (B, L); memory: (B, T, d_model) -> logits: (B, L, vocab_size)"""
        x = self.token_emb(input_ids) * math.sqrt(self.d_model)
        x = self.pos_enc(x)
        x = self.dropout(x)
        tgt_mask = self.causal_mask(input_ids.size(1), input_ids.device)
        out = self.decoder(
            tgt=x, memory=memory, tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )
        return self.output_proj(out)


class VideoCaptioningModel(nn.Module):
    def __init__(self, vocab_size: int, encoder_cfg: dict, decoder_cfg: dict, pad_id: int = 0):
        super().__init__()
        self.temporal_encoder = TemporalEncoder(
            embed_dim=encoder_cfg["embed_dim"],
            d_model=decoder_cfg["d_model"],
            num_layers=encoder_cfg["temporal_layers"],
            num_heads=encoder_cfg["temporal_heads"],
            ff_dim=encoder_cfg["temporal_ff_dim"],
            dropout=encoder_cfg["dropout"],
        )
        self.decoder = TransformerCaptionDecoder(
            vocab_size=vocab_size,
            d_model=decoder_cfg["d_model"],
            num_layers=decoder_cfg["num_layers"],
            num_heads=decoder_cfg["num_heads"],
            ff_dim=decoder_cfg["ff_dim"],
            dropout=decoder_cfg["dropout"],
            pad_id=pad_id,
        )

    def forward(self, frame_features: torch.Tensor, input_ids: torch.Tensor,
                attention_mask: torch.Tensor) -> torch.Tensor:
        memory = self.temporal_encoder(frame_features)
        tgt_key_padding_mask = attention_mask == 0  # True where padded
        return self.decoder(input_ids, memory, tgt_key_padding_mask)

    @torch.no_grad()
    def generate(self, frame_features: torch.Tensor, bos_id: int, eos_id: int, pad_id: int,
                 max_len: int = 30, beam_size: int = 3) -> list[list[int]]:
        """Simple batched beam search. frame_features: (B, T, embed_dim)."""
        device = frame_features.device
        memory = self.temporal_encoder(frame_features)  # (B, T, d_model)
        batch_size = memory.size(0)
        results = []

        for b in range(batch_size):
            mem_b = memory[b : b + 1]  # (1, T, d_model)
            beams = [([bos_id], 0.0)]
            finished = []

            for _ in range(max_len):
                candidates = []
                for seq, score in beams:
                    if seq[-1] == eos_id:
                        finished.append((seq, score))
                        continue
                    ids = torch.tensor([seq], device=device)
                    mask = torch.zeros_like(ids, dtype=torch.bool)
                    logits = self.decoder(ids, mem_b, mask)[:, -1, :]  # (1, vocab)
                    log_probs = torch.log_softmax(logits, dim=-1).squeeze(0)
                    topk = torch.topk(log_probs, beam_size)
                    for tok, lp in zip(topk.indices.tolist(), topk.values.tolist()):
                        candidates.append((seq + [tok], score + lp))

                if not candidates:
                    break
                candidates.sort(key=lambda x: x[1] / len(x[0]), reverse=True)
                beams = candidates[:beam_size]
                if all(s[-1] == eos_id for s, _ in beams):
                    finished.extend(beams)
                    break

            finished.extend(beams)
            best = max(finished, key=lambda x: x[1] / len(x[0]))[0]
            results.append(best)

        return results
