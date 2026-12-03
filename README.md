# Video Captioning

An end-to-end video captioning system: a frozen Vision Transformer extracts per-frame
embeddings, a Transformer temporal encoder fuses them across time, and a Transformer
decoder generates natural-language captions autoregressively. Trained on MSVD
(Microsoft Video Description Corpus).

## Architecture

```mermaid
flowchart LR
    V[Input video .mp4/.avi] --> S[Uniformly sample N frames]
    S --> ViT["Frozen ViT backbone\n(timm, pretrained, no grad)"]
    ViT --> F["Per-frame embeddings\n(N x 384)"]
    F --> TE["Temporal Transformer Encoder\n(positional encoding + self-attention)"]
    TE --> M["Video memory\n(N x d_model)"]
    M --> D["Transformer Decoder\n(causal self-attn + cross-attn to memory)"]
    TOK["GPT-2 BPE tokenizer"] --> D
    D --> C[Generated caption]
```

**Design choice — frozen backbone + cached features.** The target machine has a
4GB-VRAM GPU (and in practice this project trained on CPU — see Hardware below), so
rather than running the ViT forward pass on every training step, `src/extract_features.py`
runs it once per video and caches the embeddings to `data/processed/features/<video_id>.pt`.
Training then only touches the lightweight temporal encoder + decoder, which is both
fast and memory-light. The decoder is a Transformer trained from scratch (not a
pretrained GPT-2 checkpoint) — only its tokenizer (GPT-2 BPE) is reused, so vocabulary
and generation stay simple while the text side still learns from the video data.

## Project layout

```
configs/config.yaml        All paths, hyperparameters, model settings
src/
  dataset.py                Frame sampling, tokenization, Dataset/DataLoader
  preprocess.py              Clean MSVD captions, build train/val/test splits
  extract_features.py        Precompute frozen ViT frame features (cached per video)
  model.py                   Temporal encoder + Transformer decoder architecture
  train.py                   Training loop (AMP, grad clipping, checkpointing, early stopping, --resume)
  evaluate.py                 BLEU-4 / ROUGE-L / METEOR / CIDEr + sample predictions
  inference.py                CLI: caption any new .mp4/.avi video
app.py                      Gradio web demo
checkpoints/                 best_model.pth / last_model.pth
logs/                        Training logs + evaluation metrics/samples
```

## Dataset & preprocessing

[MSVD](https://www.kaggle.com/datasets/sarthakjain004/msvd-clips) provides ~1,970
short YouTube clips; captions (multiple English descriptions per clip) come from the
companion [MSVD corpus](https://www.kaggle.com/datasets/vtrnanh/msvd-dataset-corpus)
(`video_corpus.csv`). The two are joined on a composite id: `<VideoID>_<Start>_<End>`,
matching the clip filenames.

```
python -m src.preprocess          # cleans captions, writes data/processed/splits/{train,val,test}.csv
python -m src.extract_features    # caches frozen ViT features to data/processed/features/
```

Resulting split (80/10/10 by video, not by caption, so all captions of a video stay
in the same split): 1,575 / 197 / 197 videos (55,920 / 6,906 / 7,184 captions).

## Setup

```bash
pip install -r requirements.txt
```

Place your Kaggle API token at `~/.kaggle/kaggle.json`, then:

```bash
kaggle datasets download -d sarthakjain004/msvd-clips -p data/raw --unzip
kaggle datasets download -d vtrnanh/msvd-dataset-corpus -p data/raw_captions --unzip
```

**Note on this machine:** a Windows Application Control (WDAC) policy blocked the
CUDA-enabled PyTorch wheel's native DLLs (and an unrelated issue blocked newer pandas
builds). `requirements.txt` is pinned to versions that work here (CPU-only torch,
pandas==2.2.2). If your machine has no such restriction, install the CUDA build instead:
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`.

## Training

```bash
python -m src.train --sanity-check     # one batch forward/backward, verifies shapes
python -m src.train                    # full training run
python -m src.train --resume checkpoints/last_model.pth   # resume after interruption
```

Mixed precision and batch-size auto-tuning are GPU-aware; on CPU-only hardware AMP is
disabled automatically and the configured batch size is used as-is (compute, not
memory, is the bottleneck there).

## Evaluation

```bash
python -m src.evaluate --split test --checkpoint checkpoints/best_model.pth
```

Writes `logs/test_metrics.json` and `logs/test_samples.json` (ground truth vs.
predicted captions).

### Results

Trained for 9 epochs on CPU (early-stopped — validation loss stopped improving after
epoch 5; `checkpoints/best_model.pth` holds the epoch-5 weights, val_loss=3.9496).

Live-tested on 30 randomly sampled, distinct test videos with **greedy decoding**
(`beam_size=1`) — generation took 4.1s total for all 30 videos:

| Metric  | Score |
|---------|-------|
| BLEU-4  | 0.48  |
| ROUGE-L | 0.70  |
| METEOR  | not computed (needs `pycocoevalcap` + Java) |
| CIDEr   | not computed (needs `pycocoevalcap`) |

**Why greedy instead of beam search:** `VideoCaptioningModel.generate` in
`src/model.py` recomputes the whole decoded sequence from scratch at every decoding
step (no KV-cache), so with `beam_size=3` a full pass over the 197-video test set
took several hours on this CPU-only machine and was abandoned mid-run (an earlier,
much smaller `--limit 50` sample — which turned out to only cover 2 unique videos —
gave misleadingly high numbers and should be disregarded). Greedy decoding is ~3x
cheaper per step and ran the full 30-video sample in seconds, giving a trustworthy
result instead. Adding a KV-cache to `generate()` would make full-test beam search
practical if needed later.

Qualitative examples (ground truth vs. predicted), from the same 30-video run:

| Ground truth | Predicted |
|---|---|
| three women are dancing outside | three people are dancing |
| someone pours tomato sauce from a can into a kettle containing vegetables and meat | a man is pouring sauce into a pot |
| a small furry animal is biting on someone's finger | a person is playing with a small animal |
| a boy does flips on a trampoline | a man is playing with a gun |

These reflect a small Transformer decoder trained from scratch on ~1,575 videos for
a handful of CPU epochs — captions reliably capture the general scene/subject and
action (dancing, pouring, a small animal) but miss finer detail and occasionally the
specific action (flips vs. "playing with a gun"). More epochs, a larger MSR-VTT-scale
dataset, or a pretrained language decoder would improve fluency and specificity.

## Inference

```bash
python -m src.inference --video path/to/clip.mp4 --checkpoint checkpoints/best_model.pth
```

## Demo

```bash
python app.py
```

Opens a Gradio UI: upload a video, see the sampled frames, get the generated caption.

## Hardware notes

Developed on an Intel i7-11850H (8C/16T), 32GB RAM, NVIDIA T1200 (4GB VRAM) laptop.
GPU acceleration was unavailable due to the WDAC DLL block described above, so all
training/evaluation above ran on CPU (~25–30 min/epoch with the frozen-feature design).
