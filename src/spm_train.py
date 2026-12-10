# src/spm_train.py
import re
from pathlib import Path

import pandas as pd
import sentencepiece as spm


# -----------------------------
# Paths
# -----------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "Data.csv"

OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CORPUS_PATH = OUT_DIR / "spm_corpus.txt"
MODEL_PREFIX = str(OUT_DIR / "spm")  # produces spm.model + spm.vocab


# -----------------------------
# Text normalization (must match preprocess/infer)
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
    Normalization used to build the tokenizer corpus:
    - lowercase
    - expand contractions
    - keep only [a-z0-9 space ? ']
    - collapse multiple spaces
    """
    text = str(text).lower().strip()
    for short, expanded in CONTRACTIONS.items():
        text = text.replace(short, expanded)

    # keep '?' and "'" because questions often need them
    text = re.sub(r"[^a-z0-9\s\?\']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    # Load dataset
    print("Loading:", DATA_PATH)
    df = pd.read_csv(DATA_PATH).dropna(subset=["question1", "question2"])

    # Keep only duplicate pairs (paraphrase pairs)
    df = df[df["is_duplicate"] == 1].reset_index(drop=True)

    # Normalize both sides to build a clean tokenizer corpus
    q1 = df["question1"].apply(normalize_text)
    q2 = df["question2"].apply(normalize_text)

    # Write all sentences to one text file (SentencePiece training input)
    print("Writing corpus:", CORPUS_PATH)
    with open(CORPUS_PATH, "w", encoding="utf-8") as f:
        for s in q1.tolist():
            f.write(s + "\n")
        for s in q2.tolist():
            f.write(s + "\n")

    # Vocabulary size for SentencePiece BPE
    vocab_size = 16000  # you can try 12000 / 16000 / 24000

    # Train tokenizer model (BPE)
    print("Training SentencePiece BPE... vocab_size =", vocab_size)
    spm.SentencePieceTrainer.Train(
        input=str(CORPUS_PATH),
        model_prefix=MODEL_PREFIX,
        vocab_size=vocab_size,
        character_coverage=1.0,
        model_type="bpe",

        # Special token IDs (your whole pipeline depends on these)
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
    )

    print("Saved:", OUT_DIR / "spm.model")
    print("Saved:", OUT_DIR / "spm.vocab")
    print("Next: python src/preprocess.py")


if __name__ == "__main__":
    main()
