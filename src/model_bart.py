# src/model_bart.py
import re
from dataclasses import dataclass
from typing import List, Optional, Union

# -----------------------------
# Dependency check (clear error if torch is missing)
# -----------------------------
try:
    import torch
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "Missing dependency: torch.\n"
        "Install it first, then re-run:\n"
        "  pip install torch transformers sentencepiece\n"
        "If you're on Windows, install the correct torch build from the PyTorch website."
    ) from e

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# -----------------------------
# Normalization (same as your GRU pipeline)
# -----------------------------
CONTRACTIONS = {
    "don't": "do not",
    "can't": "cannot",
    "i'm": "i am",
    "it's": "it is",
    "that's": "that is",
    "isn't": "is not",
}

_ALLOWED = re.compile(r"[^a-z0-9\s\?\']")
_SPACES = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """
    Normalize text exactly like your GRU pipeline:
      1) lowercase + strip
      2) expand a small contractions set
      3) keep only: [a-z0-9 space ? ']
      4) collapse multiple spaces into one
    """
    s = str(text).lower().strip()
    for short, expanded in CONTRACTIONS.items():
        s = s.replace(short, expanded)
    s = _ALLOWED.sub(" ", s)
    s = _SPACES.sub(" ", s).strip()
    return s


# -----------------------------
# Config
# -----------------------------
@dataclass
class BartConfig:
    # KEEP as-is (you said don't change this part)
    model_name: str = "eugenesiow/bart-paraphrase"
    device: Optional[str] = None  # "cuda" / "cpu" / None(auto)


class BartParaphraser:
    """
    Minimal wrapper around a HuggingFace BART paraphraser.

    Key points:
      - preprocess() applies the SAME normalization as your GRU pipeline
      - paraphrase(): single input -> one string (or K strings if return_k>1)
      - paraphrase_batch(): list of inputs -> list of outputs (or list of K outputs per input)

    Fair metric comparison (deterministic):
      - do_sample=False
      - num_beams=5
    """

    def __init__(self, cfg: BartConfig = BartConfig()):
        self.cfg = cfg

        # If cfg.device is None -> auto-select CUDA when available, else CPU
        self.device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Load tokenizer + model from HuggingFace
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(cfg.model_name).to(self.device)
        self.model.eval()  # inference mode (disables dropout etc.)

    # -----------------------------
    # Small helpers
    # -----------------------------
    def preprocess(self, text: str) -> str:
        """Apply the same normalization used in your GRU pipeline."""
        return normalize_text(text)

    def _gen_kwargs(
        self,
        *,
        num_beams: int,
        max_len: int,
        min_len: int,
        no_repeat_ngram_size: int,
        length_penalty: float,
        do_sample: bool,
        top_p: float,
        temperature: float,
        num_return_sequences: int,
        repetition_penalty: float,
        num_beam_groups: Optional[int],
        diversity_penalty: Optional[float],
    ) -> dict:
        """
        Build kwargs for transformers' model.generate().

        IMPORTANT:
          - We never pass None values into generate()
          - We only pass sampling args (top_p/temperature) if do_sample=True
          - Diverse beam search args are only passed if both values are provided
        """
        kw = {
            "num_beams": int(num_beams),
            "max_length": int(max_len),
            "min_length": int(min_len),
            "no_repeat_ngram_size": int(no_repeat_ngram_size),
            "length_penalty": float(length_penalty),
            "early_stopping": True,
            "do_sample": bool(do_sample),
            "num_return_sequences": int(num_return_sequences),
            "repetition_penalty": float(repetition_penalty),
        }

        # Sampling (for diversity). Not recommended for strict metric comparisons.
        if do_sample:
            kw["top_p"] = float(top_p)
            kw["temperature"] = float(temperature)

        # Optional "diverse beam search" (usually used with do_sample=False)
        if num_beam_groups is not None and diversity_penalty is not None:
            kw["num_beam_groups"] = int(num_beam_groups)
            kw["diversity_penalty"] = float(diversity_penalty)

        return kw

    # -----------------------------
    # Public API
    # -----------------------------
    @torch.inference_mode()
    def paraphrase(
        self,
        text: str,
        # Defaults = deterministic (good for fair comparison)
        num_beams: int = 5,
        max_len: int = 64,
        min_len: int = 5,
        no_repeat_ngram_size: int = 3,
        length_penalty: float = 1.0,
        do_sample: bool = False,
        top_p: float = 0.92,
        temperature: float = 1.05,
        repetition_penalty: float = 1.05,
        return_k: int = 1,
        num_beam_groups: Optional[int] = None,
        diversity_penalty: Optional[float] = None,
    ) -> Union[str, List[str]]:
        """
        Generate paraphrase(s) for a single input sentence.

        Returns:
          - return_k == 1  -> str
          - return_k > 1   -> List[str]

        Notes:
          - If do_sample=False (beam search), HuggingFace requires return_k <= num_beams.
            We enforce that by increasing num_beams when needed.
        """
        text_n = self.preprocess(text)

        # Tokenize to PyTorch tensors
        inputs = self.tokenizer(
            text_n,
            return_tensors="pt",
            truncation=True,
            max_length=128,
        ).to(self.device)

        k = max(1, int(return_k))

        # Beam-search constraint: can't return more sequences than beams
        if (not do_sample) and k > num_beams:
            num_beams = k

        kw = self._gen_kwargs(
            num_beams=num_beams,
            max_len=max_len,
            min_len=min_len,
            no_repeat_ngram_size=no_repeat_ngram_size,
            length_penalty=length_penalty,
            do_sample=do_sample,
            top_p=top_p,
            temperature=temperature,
            num_return_sequences=k,
            repetition_penalty=repetition_penalty,
            num_beam_groups=num_beam_groups,
            diversity_penalty=diversity_penalty,
        )

        out_ids = self.model.generate(**inputs, **kw)

        # Decode ids -> strings, then strip empty outputs
        outs = [
            s.strip()
            for s in self.tokenizer.batch_decode(out_ids, skip_special_tokens=True)
            if s.strip()
        ]

        # Safety fallback (should rarely happen)
        if not outs:
            outs = [""]

        return outs[0] if k == 1 else outs[:k]

    @torch.inference_mode()
    def paraphrase_batch(
        self,
        texts: List[str],
        # Defaults = deterministic (good for fair comparison)
        num_beams: int = 5,
        max_len: int = 64,
        min_len: int = 5,
        no_repeat_ngram_size: int = 3,
        length_penalty: float = 1.0,
        do_sample: bool = False,
        top_p: float = 0.92,
        temperature: float = 1.05,
        repetition_penalty: float = 1.05,
        return_k: int = 1,
        num_beam_groups: Optional[int] = None,
        diversity_penalty: Optional[float] = None,
    ) -> List[Union[str, List[str]]]:
        """
        Generate paraphrase(s) for a batch of inputs.

        Returns:
          - return_k == 1 -> List[str]
          - return_k > 1  -> List[List[str]]   (k outputs per input)

        Notes:
          - HuggingFace returns outputs as a flat list when num_return_sequences > 1.
            We regroup them back per input.
        """
        texts_n = [self.preprocess(t) for t in texts]

        inputs = self.tokenizer(
            texts_n,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
        ).to(self.device)

        k = max(1, int(return_k))

        # Beam-search constraint: can't return more sequences than beams
        if (not do_sample) and k > num_beams:
            num_beams = k

        kw = self._gen_kwargs(
            num_beams=num_beams,
            max_len=max_len,
            min_len=min_len,
            no_repeat_ngram_size=no_repeat_ngram_size,
            length_penalty=length_penalty,
            do_sample=do_sample,
            top_p=top_p,
            temperature=temperature,
            num_return_sequences=k,
            repetition_penalty=repetition_penalty,
            num_beam_groups=num_beam_groups,
            diversity_penalty=diversity_penalty,
        )

        out_ids = self.model.generate(**inputs, **kw)
        outs = [s.strip() for s in self.tokenizer.batch_decode(out_ids, skip_special_tokens=True)]

        # If only 1 output per input, it's already aligned
        if k == 1:
            return outs

        # Otherwise regroup flat outputs back into chunks of size k
        grouped: List[List[str]] = []
        idx = 0
        for _ in range(len(texts)):
            grouped.append([o for o in outs[idx : idx + k] if o])
            idx += k
        return grouped
