# Video Captioning

An end-to-end video captioning system. The deployed app (`streamlit_app.py`) uses a
**pretrained video captioning model** (TimeSformer + GPT-2, fine-tuned on MSR-VTT) as
its primary caption source, with an optional side-by-side comparison against our own
**from-scratch model** (frozen ViT encoder → Transformer temporal encoder →
Transformer decoder, trained on MSVD). See "Why two models?" below for why the
pretrained one is more accurate in practice, and what our own model still
demonstrates.

**On accuracy:** no video captioning model — including state-of-the-art ones — is
100% accurate. A clip can usually be described correctly in several different ways,
and models occasionally misjudge fine detail (an object, a count, a gender) even when
they get the overall scene and action right. What's below is a transparent, honestly
live-tested comparison, not a claim of perfection.

## Why two models?

Our own small model was trained from scratch on only 1,575 MSVD clips for a handful
of CPU epochs — it tends to get the general subject/action right but misses detail,
and is a good demonstration of the full pipeline (feature extraction → temporal
encoder → decoder → beam search) built for this project. To get genuinely more
accurate captions, this project also integrates **transfer learning**: a model
already pretrained on hundreds of thousands of real video-caption pairs
(MSR-VTT), used as-is. Live comparison on 5 random test videos:

| Ground truth | Our model | Pretrained BLIP (single frame) | Pretrained video model (recommended) |
|---|---|---|---|
| a boy does flips on a trampoline | a man is playing with a gun | a man is jumping on a tram... *(degenerate)* | **a man jumps on a trampoline and does a back flip** |
| three women are dancing outside | three people are dancing | two men in white robes walking through a field | **a group of people are dancing in the middle of a field** |
| baby/boy taking a bath under a faucet | a child is taking a shower | a young boy standing in front of a bathroom mirror | **a little boy is washing his hands in the bathroom** |
| someone cuts stem off leaves, rolls, chops them | a woman is slicing some herbs | a person cutting a piece of carrot on a cutting board | a man is demonstrating how to make a vegetable salad |
| a man emerges from a puddle of muddy water | a man is carrying a big fish | a man singing into a microphone in the dark | a woman is seen in the mud and a man is talking to her |

Two clear findings:
- **Single-frame models (BLIP) structurally can't capture motion/action** — they
  only see one picture, so anything defined by movement (dancing, flips, emerging)
  is often wrong even though object/scene detail can be good.
- **A model pretrained on actual *video* data (`src/video_llm_caption.py`,
  `Neleac/timesformer-gpt2-video-captioning`) does noticeably better** than both
  single-frame captioning and our own from-scratch model, because it has already
  seen motion patterns across a huge, diverse video dataset.

`src/pretrained_caption.py` (BLIP, single-frame) is kept in the repo for reference/
comparison but is not used by the app.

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
  inference.py                CLI: caption any new .mp4/.avi video with our own model
  video_llm_caption.py        CLI: caption any video with the pretrained video model (recommended)
  pretrained_caption.py       CLI: caption any video with pretrained BLIP, single-frame (reference only)
  video_qa.py                 CLI/library: answer a free-form question about a video (pretrained BLIP-VQA)
app.py                      Gradio web demo (our own model)
streamlit_app.py             Streamlit web demo (pretrained video model + optional comparison) — the deployed app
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
python app.py                 # Gradio UI (our own model)
streamlit run streamlit_app.py  # Streamlit UI (recommended — pretrained video model + Q&A)
```

Opens a UI: upload a video, see the sampled frames, get the generated caption.

## Ask about people & objects (Video Q&A)

The Streamlit app also lets you type a free-form question about who or what is in
the video (`src/video_qa.py`, using the pretrained `Salesforce/blip-vqa-base` model).
The question is asked against 5 frames spread across the clip and the most common
answer is kept, which helps when a single frame doesn't show the thing being asked
about.

```bash
python -m src.video_qa --video path/to/clip.mp4 --question "What is the person holding?"
```

**Be honest about its limits:** this is a single pretrained model's best guess, not
a guarantee. In live testing it correctly answered "jumping" for what a person was
doing on a trampoline, and "dancing" for a group of women — but answered "pool"
instead of "trampoline" when asked what object the person was using, and said "4"
instead of "3" when asked to count people. It's noticeably better at actions than
at precise object identification or counting — a known limitation of this class of
model, not a bug in the integration.

## Hardware notes

Developed on an Intel i7-11850H (8C/16T), 32GB RAM, NVIDIA T1200 (4GB VRAM) laptop.
GPU acceleration was unavailable due to the WDAC DLL block described above, so all
training/evaluation above ran on CPU (~25–30 min/epoch with the frozen-feature design).
