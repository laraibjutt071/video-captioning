"""Training loop: mixed precision, gradient clipping, LR warmup, checkpointing, early stopping.

Usage:
    python -m src.train --config configs/config.yaml
"""
import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from src.dataset import get_tokenizer, make_dataloader
from src.model import VideoCaptioningModel
from src.utils import get_device, get_logger, load_config, set_seed


def pick_batch_size(default: int, device: torch.device) -> int:
    """Shrink batch size automatically only on small-VRAM GPUs; CPU runs use the
    configured batch size since compute (not memory) is the bottleneck there."""
    if device.type != "cuda":
        return default
    try:
        total_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    except Exception:
        return default
    if total_mem_gb < 6:
        return min(default, 8)
    if total_mem_gb < 12:
        return min(default, 16)
    return default


def warmup_lambda(step: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return max(step, 1) / warmup_steps
    return 1.0


def run_epoch(model, loader, optimizer, scheduler, scaler, criterion, device, cfg, logger,
              epoch: int, train: bool = True):
    model.train() if train else model.eval()
    total_loss, n_batches = 0.0, 0
    grad_clip = cfg["train"]["grad_clip"]
    amp = cfg["train"]["amp"] and device.type == "cuda"

    for step, batch in enumerate(loader):
        features = batch["features"].to(device, non_blocking=True)
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)

        decoder_input = input_ids[:, :-1]
        decoder_target = input_ids[:, 1:]
        decoder_mask = attention_mask[:, :-1]

        with torch.set_grad_enabled(train):
            with torch.autocast(device_type=device.type, enabled=amp,
                                 dtype=torch.float16 if device.type == "cuda" else torch.bfloat16):
                logits = model(features, decoder_input, decoder_mask)
                loss = criterion(logits.reshape(-1, logits.size(-1)), decoder_target.reshape(-1))

            if train:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
                scheduler.step()

        total_loss += loss.item()
        n_batches += 1

        if train and step % cfg["train"]["log_every"] == 0:
            logger.info(f"epoch={epoch} step={step}/{len(loader)} loss={loss.item():.4f} "
                        f"lr={scheduler.get_last_lr()[0]:.2e}")

    return total_loss / max(n_batches, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--sanity-check", action="store_true",
                         help="Run a single small batch forward/backward pass and exit.")
    parser.add_argument("--resume", default=None,
                         help="Path to a checkpoint (e.g. checkpoints/last_model.pth) to resume from.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = get_logger("train", cfg["paths"]["log_dir"])
    set_seed(cfg["data"]["seed"])
    device = get_device(cfg["device"])
    logger.info(f"Using device: {device}")

    tokenizer = get_tokenizer(cfg["decoder"]["tokenizer"])
    vocab_size = len(tokenizer)
    pad_id = tokenizer.pad_token_id
    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id

    batch_size = pick_batch_size(cfg["train"]["batch_size"], device)
    logger.info(f"Using batch_size={batch_size}")

    splits_dir = Path(cfg["paths"]["splits_dir"])
    train_loader = make_dataloader(
        str(splits_dir / "train.csv"), cfg["paths"]["features_dir"], tokenizer,
        batch_size, cfg["data"]["max_caption_len"], cfg["train"]["num_workers"], shuffle=True,
    )
    val_loader = make_dataloader(
        str(splits_dir / "val.csv"), cfg["paths"]["features_dir"], tokenizer,
        batch_size, cfg["data"]["max_caption_len"], cfg["train"]["num_workers"], shuffle=False,
    )

    model = VideoCaptioningModel(vocab_size, cfg["encoder"], cfg["decoder"], pad_id).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id, label_smoothing=cfg["train"]["label_smoothing"])
    optimizer = AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])

    if args.sanity_check:
        logger.info("Running sanity check on one batch...")
        batch = next(iter(train_loader))
        features = batch["features"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        logits = model(features, input_ids[:, :-1], attention_mask[:, :-1])
        loss = criterion(logits.reshape(-1, logits.size(-1)), input_ids[:, 1:].reshape(-1))
        loss.backward()
        logger.info(f"Sanity check passed. features={features.shape} logits={logits.shape} loss={loss.item():.4f}")
        return

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * cfg["train"]["num_epochs"]
    scaler = torch.cuda.amp.GradScaler() if (cfg["train"]["amp"] and device.type == "cuda") else None

    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    patience = cfg["train"]["early_stopping_patience"]
    patience_counter = 0
    start_epoch = 1
    completed_steps = 0

    if args.resume:
        logger.info(f"Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt["epoch"] + 1
        completed_steps = (start_epoch - 1) * steps_per_epoch
        best_val_loss = ckpt.get("best_val_loss", ckpt.get("val_loss", float("inf")))
        logger.info(f"Resumed at epoch={start_epoch} best_val_loss={best_val_loss:.4f}")

    # LambdaLR requires 'initial_lr' pre-set on param groups whenever last_epoch != -1.
    for group in optimizer.param_groups:
        group.setdefault("initial_lr", group["lr"])
    # last_epoch=completed_steps-1 fast-forwards the schedule so warmup isn't repeated on resume.
    scheduler = LambdaLR(optimizer, lr_lambda=lambda s: warmup_lambda(s, cfg["train"]["warmup_steps"]),
                          last_epoch=completed_steps - 1)

    for epoch in range(start_epoch, cfg["train"]["num_epochs"] + 1):
        t0 = time.time()
        train_loss = run_epoch(model, train_loader, optimizer, scheduler, scaler, criterion,
                                device, cfg, logger, epoch, train=True)
        val_loss = run_epoch(model, val_loader, optimizer, scheduler, scaler, criterion,
                              device, cfg, logger, epoch, train=False)
        dt = time.time() - t0
        logger.info(f"epoch={epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f} time={dt:.1f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save({
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "config": cfg,
                "vocab_size": vocab_size,
                "epoch": epoch,
                "val_loss": val_loss,
                "best_val_loss": best_val_loss,
            }, ckpt_dir / "best_model.pth")
            logger.info(f"Saved new best checkpoint (val_loss={val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
                break

        torch.save({
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "config": cfg,
            "vocab_size": vocab_size,
            "epoch": epoch,
            "val_loss": val_loss,
            "best_val_loss": best_val_loss,
        }, ckpt_dir / "last_model.pth")


if __name__ == "__main__":
    main()
