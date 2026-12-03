"""Clean MSVD captions, map them to video ids, and build train/val/test splits.

Expects (after `kaggle datasets download`) a raw annotations file with at least
video id and caption columns, and a directory of video clips. Column names vary
across Kaggle re-uploads of MSVD, so this script tries a list of common aliases.
Run:
    python -m src.preprocess --config configs/config.yaml
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils import clean_caption, load_config, set_seed

VIDEO_ID_ALIASES = ["video_id", "VideoID", "video", "VideoId", "vid", "id"]
CAPTION_ALIASES = ["caption", "Description", "Caption", "sentence", "description", "text"]


def find_column(df: pd.DataFrame, aliases: list[str]) -> str:
    for a in aliases:
        if a in df.columns:
            return a
    raise ValueError(f"None of the expected columns {aliases} found in {list(df.columns)}")


def load_msvd_corpus(captions_dir: Path) -> pd.DataFrame:
    """MSVD's classic video_corpus.csv: VideoID,Start,End,...,Language,Description.

    Video clip files are named "<VideoID>_<Start>_<End>.avi", so the composite
    video_id used throughout this project is built the same way to join the two.
    """
    corpus_path = next(captions_dir.rglob("video_corpus.csv"))
    df = pd.read_csv(corpus_path)
    df = df[df["Language"] == "English"].copy()
    df["video_id"] = (
        df["VideoID"].astype(str) + "_" + df["Start"].astype(str) + "_" + df["End"].astype(str)
    )
    return df.rename(columns={"Description": "caption"})[["video_id", "caption"]]


def load_raw_annotations(raw_dir: Path) -> pd.DataFrame:
    candidates = list(raw_dir.rglob("*.csv")) + list(raw_dir.rglob("*.txt")) + list(raw_dir.rglob("*.json"))
    if not candidates:
        raise FileNotFoundError(f"No annotation file (.csv/.txt/.json) found under {raw_dir}")

    best_df = None
    for path in candidates:
        try:
            if path.suffix == ".json":
                df = pd.read_json(path)
            else:
                df = pd.read_csv(path)
        except Exception:
            continue
        cols = set(df.columns)
        if any(a in cols for a in VIDEO_ID_ALIASES) and any(a in cols for a in CAPTION_ALIASES):
            best_df = df
            break
    if best_df is None:
        raise FileNotFoundError(
            f"Could not find a file with recognizable video-id/caption columns under {raw_dir}. "
            f"Inspect the dataset manually and adjust VIDEO_ID_ALIASES / CAPTION_ALIASES."
        )
    return best_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["data"]["seed"])

    captions_dir = Path(cfg["paths"].get("captions_dir", ""))
    msvd_corpus = captions_dir / "video_corpus.csv" if captions_dir else None
    if msvd_corpus and msvd_corpus.exists():
        df = load_msvd_corpus(captions_dir)
    else:
        raw_dir = Path(cfg["paths"]["raw_dir"])
        df = load_raw_annotations(raw_dir)
        vid_col = find_column(df, VIDEO_ID_ALIASES)
        cap_col = find_column(df, CAPTION_ALIASES)
        df = df[[vid_col, cap_col]].rename(columns={vid_col: "video_id", cap_col: "caption"})

    df["video_id"] = df["video_id"].astype(str).str.replace(r"\.(avi|mp4|mkv|webm)$", "", regex=True)
    df["caption"] = df["caption"].astype(str).map(clean_caption)
    df = df[df["caption"].str.len() > 0].drop_duplicates()

    videos_dir = Path(cfg["paths"]["videos_dir"])
    available_ids = {p.stem for p in videos_dir.glob("*") if p.suffix.lower() in (".avi", ".mp4", ".mkv", ".webm")}
    before = df["video_id"].nunique()
    df = df[df["video_id"].isin(available_ids)]
    after = df["video_id"].nunique()
    print(f"Matched {after}/{before} caption-referenced video ids to files in {videos_dir}")

    out_ann = Path(cfg["paths"]["annotations_file"])
    out_ann.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_ann, index=False)
    print(f"Wrote {len(df)} cleaned (video_id, caption) pairs to {out_ann}")

    video_ids = sorted(df["video_id"].unique())
    train_ids, temp_ids = train_test_split(
        video_ids, train_size=cfg["data"]["train_split"], random_state=cfg["data"]["seed"])
    val_frac = cfg["data"]["val_split"] / (cfg["data"]["val_split"] + cfg["data"]["test_split"])
    val_ids, test_ids = train_test_split(temp_ids, train_size=val_frac, random_state=cfg["data"]["seed"])

    splits_dir = Path(cfg["paths"]["splits_dir"])
    splits_dir.mkdir(parents=True, exist_ok=True)
    for name, ids in [("train", train_ids), ("val", val_ids), ("test", test_ids)]:
        split_df = df[df["video_id"].isin(ids)]
        split_df.to_csv(splits_dir / f"{name}.csv", index=False)
        print(f"{name}: {len(ids)} videos, {len(split_df)} captions -> {splits_dir / f'{name}.csv'}")


if __name__ == "__main__":
    main()
