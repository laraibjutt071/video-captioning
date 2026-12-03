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

| Metric  | Score (2-video sample*) |
|---------|-------|
| BLEU-4  | 0.696 |
| ROUGE-L | 0.885 |
| METEOR  | not available (needs `pycocoevalcap` + Java) |
| CIDEr   | not available (needs `pycocoevalcap`) |

\* **Known limitation:** `evaluate.py --split test` runs beam search (no KV-cache) and
was impractically slow on this CPU-only machine — a full pass over all 197 test videos
did not finish in several hours of wall-clock time. The numbers above come from
`--limit 50`, which (since `test.csv` has ~36 caption rows per video, grouped
contiguously) only reached 2 unique videos — not a statistically meaningful sample.
Treat these as a sanity check, not a real benchmark. To get a trustworthy full-test
score, add KV-caching to `VideoCaptioningModel.generate` in `src/model.py` (currently
recomputes the whole decoded sequence from scratch at every step) before re-running
evaluation, or evaluate with greedy decoding (`beam_size=1`) for a quick speedup.

Qualitative examples (ground truth vs. predicted):

| Ground truth | Predicted |
|---|---|
| a bird in a sink keeps getting under the running water from a faucet | a little girl is taking a bath |
| a woman gallops on a horse | a woman is riding a horse |

These reflect a small Transformer decoder trained from scratch on ~1,575 videos for
a handful of CPU epochs — captions capture the general scene/subject but miss finer
detail. More epochs, a larger MSR-VTT-scale dataset, or a pretrained language decoder
would improve fluency and specificity.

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
