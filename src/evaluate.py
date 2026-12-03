"""Evaluate a trained checkpoint on a split: BLEU-4, METEOR, ROUGE-L, CIDEr.

Usage:
    python -m src.evaluate --config configs/config.yaml --split test --checkpoint checkpoints/best_model.pth
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from tqdm import tqdm

from src.dataset import VideoCaptionDataset, collate_fn, get_tokenizer
from src.model import VideoCaptioningModel
from src.utils import get_device, get_logger, load_config


def compute_bleu4(references: dict, hypotheses: dict) -> float:
    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu

    refs, hyps = [], []
    for vid, hyp in hypotheses.items():
        refs.append([r.split() for r in references[vid]])
        hyps.append(hyp.split())
    smoothie = SmoothingFunction().method4
    return corpus_bleu(refs, hyps, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie)


def compute_rouge_l(references: dict, hypotheses: dict) -> float:
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = []
    for vid, hyp in hypotheses.items():
        best = max(scorer.score(ref, hyp)["rougeL"].fmeasure for ref in references[vid])
        scores.append(best)
    return sum(scores) / max(len(scores), 1)


def compute_meteor_cider(references: dict, hypotheses: dict) -> dict:
    """Uses pycocoevalcap if available (needs Java for METEOR); otherwise returns None for each."""
    try:
        from pycocoevalcap.meteor.meteor import Meteor
        from pycocoevalcap.cider.cider import Cider
    except Exception:
        return {"METEOR": None, "CIDEr": None}

    gts = {vid: refs for vid, refs in references.items() if vid in hypotheses}
    res = {vid: [hyp] for vid, hyp in hypotheses.items()}
    out = {}
    try:
        meteor_score, _ = Meteor().compute_score(gts, res)
        out["METEOR"] = meteor_score
    except Exception as e:
        out["METEOR"] = None
    try:
        cider_score, _ = Cider().compute_score(gts, res)
        out["CIDEr"] = cider_score
    except Exception:
        out["CIDEr"] = None
    return out


@torch.no_grad()
def generate_captions(model, dataset, tokenizer, device, beam_size, max_len, limit=None):
    hypotheses, samples = {}, []
    n = len(dataset) if limit is None else min(limit, len(dataset))
    for i in tqdm(range(n), desc="Generating"):
        item = dataset[i]
        features = item["features"].unsqueeze(0).to(device)
        seqs = model.generate(features, tokenizer.bos_token_id, tokenizer.eos_token_id,
                               tokenizer.pad_token_id, max_len=max_len, beam_size=beam_size)
        text = tokenizer.decode(seqs[0], skip_special_tokens=True).strip()
        vid = item["video_id"]
        if vid not in hypotheses:
            hypotheses[vid] = text
            samples.append({"video_id": vid, "ground_truth": item["caption"], "predicted": text})
    return hypotheses, samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pth")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of videos (debug/speed).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = get_logger("evaluate", cfg["paths"]["log_dir"])
    device = get_device(cfg["device"])

    tokenizer = get_tokenizer(cfg["decoder"]["tokenizer"])
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = VideoCaptioningModel(ckpt["vocab_size"], cfg["encoder"], cfg["decoder"],
                                  tokenizer.pad_token_id).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    split_csv = Path(cfg["paths"]["splits_dir"]) / f"{args.split}.csv"
    dataset = VideoCaptionDataset(str(split_csv), cfg["paths"]["features_dir"], tokenizer,
                                   cfg["data"]["max_caption_len"])

    references = defaultdict(list)
    for i in range(len(dataset.df)):
        row = dataset.df.iloc[i]
        from src.utils import clean_caption
        references[str(row["video_id"])].append(clean_caption(str(row["caption"])))

    hypotheses, samples = generate_captions(
        model, dataset, tokenizer, device,
        cfg["inference"]["beam_size"], cfg["inference"]["max_len"], limit=args.limit,
    )

    bleu4 = compute_bleu4(references, hypotheses)
    rouge_l = compute_rouge_l(references, hypotheses)
    extra = compute_meteor_cider(references, hypotheses)

    results = {"BLEU-4": bleu4, "ROUGE-L": rouge_l, **extra}
    logger.info(f"[{args.split}] metrics: {results}")

    out_dir = Path(cfg["paths"]["log_dir"])
    with open(out_dir / f"{args.split}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(out_dir / f"{args.split}_samples.json", "w", encoding="utf-8") as f:
        json.dump(samples[:50], f, indent=2)

    print(json.dumps(results, indent=2))
    print("\nSample predictions (first 10):")
    for s in samples[:10]:
        print(f"  [{s['video_id']}] GT: {s['ground_truth']}")
        print(f"              Pred: {s['predicted']}")


if __name__ == "__main__":
    main()
