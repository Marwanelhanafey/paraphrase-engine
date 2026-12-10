# src/preprocess.py
import re
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sentencepiece as spm


# -----------------------------
# Project paths
# -----------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "Data.csv"

OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SPM_MODEL = OUT_DIR / "spm.model"

# Fixed sequence length (everything will be padded/truncated to this)
MAX_LEN = 40


# -----------------------------
# Text normalization rules
# -----------------------------
CONTRACTIONS = {
    "don't": "do not",
    "can't": "cannot",
    "i'm": "i am",
    "it's": "it is",
    "that's": "that is",
    "isn't": "is not",
}

def normalize_text(text: str) -> str:
    """
    Normalize text exactly like training/inference:
    - lowercase
    - expand contractions
    - keep only [a-z0-9 space ? ']
    - collapse multiple spaces
    """
    text = str(text).lower().strip()
    for short, expanded in CONTRACTIONS.items():
        text = text.replace(short, expanded)
    text = re.sub(r"[^a-z0-9\s\?\']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# -----------------------------
# Padding helper
# -----------------------------
def pad_post(seqs, max_len, pad_id):
    """
    Post-pad sequences to (N, max_len).
    If a sequence is longer than max_len, it is truncated.
    """
    out = np.full((len(seqs), max_len), pad_id, dtype=np.int32)
    for i, s in enumerate(seqs):
        s = s[:max_len]
        out[i, :len(s)] = np.array(s, dtype=np.int32)
    return out


def main():
    # SentencePiece model must exist (created by spm_train.py)
    if not SPM_MODEL.exists():
        raise FileNotFoundError(f"Missing {SPM_MODEL}. Run: python src/spm_train.py")

    # Load tokenizer
    sp = spm.SentencePieceProcessor()
    sp.load(str(SPM_MODEL))

    # Special token ids (must match what you used in spm_train.py)
    pad_id = int(sp.pad_id())
    bos_id = int(sp.bos_id())
    eos_id = int(sp.eos_id())
    unk_id = int(sp.unk_id())  # saved in meta for later use

    # Load dataset
    print("Loading:", DATA_PATH)
    df = pd.read_csv(DATA_PATH).dropna(subset=["question1", "question2"]).reset_index(drop=True)

    # Keep only paraphrase pairs (duplicate questions)
    df = df[df["is_duplicate"] == 1].reset_index(drop=True)

    # Normalize before dedup so that duplicates are detected correctly
    df["question1"] = df["question1"].apply(normalize_text)
    df["question2"] = df["question2"].apply(normalize_text)

    # Remove ordered duplicates: (q1, q2)
    df = df.drop_duplicates(subset=["question1", "question2"]).reset_index(drop=True)

    # Remove unordered duplicates: treat (A,B) the same as (B,A)
    qmin = df[["question1", "question2"]].min(axis=1)
    qmax = df[["question1", "question2"]].max(axis=1)
    df["pair_key"] = qmin + " ||| " + qmax
    df = df.drop_duplicates(subset=["pair_key"]).reset_index(drop=True)

    # Optional: remove identical pairs after normalization (leave commented to keep same behavior)
    # df = df[df["question1"] != df["question2"]].reset_index(drop=True)

    # Data augmentation: swap (q1,q2) -> (q2,q1) to train both directions
    df_swapped = df.copy()
    df_swapped[["question1", "question2"]] = df_swapped[["question2", "question1"]]
    df = pd.concat([df, df_swapped], ignore_index=True)

    # Swapping can recreate duplicates, so dedup again on ordered pairs
    df = df.drop_duplicates(subset=["question1", "question2"]).reset_index(drop=True)

    print("Pairs after filter+normalize+dedup+augment:", len(df))

    # Encode each sentence as: [BOS] + tokens + [EOS]
    q1_ids = df["question1"].apply(lambda s: [bos_id] + sp.encode(s, out_type=int) + [eos_id]).tolist()
    q2_ids = df["question2"].apply(lambda s: [bos_id] + sp.encode(s, out_type=int) + [eos_id]).tolist()

    # Pad to fixed length => training arrays
    X = pad_post(q1_ids, MAX_LEN, pad_id)
    Y = pad_post(q2_ids, MAX_LEN, pad_id)

    # Save arrays (used by train.py)
    np.save(OUT_DIR / "X.npy", X)
    np.save(OUT_DIR / "Y.npy", Y)

    # Save meta info needed by training/inference
    meta = {
        "MAX_LEN": MAX_LEN,
        "vocab_size": int(sp.get_piece_size()),
        "pad_id": pad_id,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "unk_id": unk_id,
        "tokenizer": "sentencepiece_bpe",
    }
    with open(OUT_DIR / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)

    print("Saved:")
    print(" - outputs/X.npy")
    print(" - outputs/Y.npy")
    print(" - outputs/meta.json")
    print("Next: python src/train.py")


if __name__ == "__main__":
    main()
