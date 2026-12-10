# src/gui_compare.py
# CompareGUI:
# - Runs YOUR seq2seq model (BiGRU/GRU + Bahdanau attention + SentencePiece)
# - Runs BART paraphraser (eugenesiow/bart-paraphrase)
# - Optionally computes BLEU / ROUGE-L / BERTScore if user provides a reference
# - Shows outputs + speed + metric winners in a Tkinter GUI

import re
import json
import time
from pathlib import Path
import threading

import numpy as np
import tensorflow as tf
import sentencepiece as spm
import tkinter as tk
from tkinter import ttk, messagebox

# Friendly error if "evaluate" isn't installed
try:
    import evaluate
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "Missing dependency: evaluate.\n"
        "Install it first:\n"
        "  pip install evaluate sacrebleu rouge-score bert-score\n"
    ) from e

# Your attention layer needed to load Keras model
from model import BahdanauAttention
# BART wrapper
from model_bart import BartParaphraser, BartConfig


# =============================
# Paths / Files
# =============================
# ROOT = project root folder
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"

# Saved Keras checkpoint (best validation loss)
CKPT_PATH = OUT_DIR / "checkpoints" / "best_model.keras"

# Meta file contains token IDs + max length
META_PATH = OUT_DIR / "meta.json"

# SentencePiece model trained by spm_train.py
SPM_MODEL = OUT_DIR / "spm.model"


# =============================
# Normalization (must match preprocess + inference)
# =============================
# Contraction expansion (same as your training pipeline)
CONTRACTIONS = {
    "don't": "do not",
    "can't": "cannot",
    "i'm": "i am",
    "it's": "it is",
    "that's": "that is",
    "isn't": "is not",
}

# Regex to keep only: a-z, 0-9, whitespace, ?, '
_ALLOWED = re.compile(r"[^a-z0-9\s\?\']")
# Regex to collapse multiple spaces
_SPACES = re.compile(r"\s+")


def load_json(path: Path):
    """Read a JSON file and return dict."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_text(text: str) -> str:
    """
    Normalization used in BOTH training and inference:
      1) lowercase
      2) expand contractions
      3) remove everything except [a-z0-9 space ? ']
      4) collapse spaces
    """
    s = str(text).lower().strip()
    for short, expanded in CONTRACTIONS.items():
        s = s.replace(short, expanded)
    s = _ALLOWED.sub(" ", s)
    s = _SPACES.sub(" ", s).strip()
    return s


# =============================
# Your model: inference helpers
# =============================
def pad_post_1(seq, max_len, pad_id):
    """
    Pad a single token list to fixed shape (1, max_len).
    - seq: list[int]
    - returns numpy array shape (1, max_len)
    """
    out = np.full((1, max_len), pad_id, dtype=np.int32)
    seq = seq[:max_len]  # truncate if too long
    out[0, :len(seq)] = np.asarray(seq, dtype=np.int32)
    return out


def build_inference_models_from_training(model, max_len, pad_id):
    """
    Convert your TRAINING model into two inference models:

    1) encoder_model:
       input: encoder token IDs (B, max_len)
       output: enc_outputs, init_state, enc_mask

    2) decoder_model (single step):
       input: last token (B,1), enc_outputs, state, enc_mask
       output: prob distribution over vocab + next state

    This allows beam search decoding token-by-token.
    """

    # ---- Detect which encoder exists (GRU vs BiGRU) ----
    if any(l.name == "enc_gru" for l in model.layers):
        # Single GRU encoder
        enc_rnn = model.get_layer("enc_gru")
        hid_dim = int(enc_rnn.units)
        enc_is_bigru = False
    elif any(l.name == "enc_bigru" for l in model.layers):
        # Bidirectional GRU encoder
        enc_rnn = model.get_layer("enc_bigru")
        hid_dim = int(enc_rnn.forward_layer.units) + int(enc_rnn.backward_layer.units)
        enc_is_bigru = True
    else:
        raise ValueError("Encoder layer not found. Expected enc_gru or enc_bigru.")

    # ---- Encoder graph reconstruction ----
    # Reuse same input tensor used in the original model
    enc_inputs = model.get_layer("encoder_inputs").input

    # Reuse trained embedding layer
    enc_emb_layer = model.get_layer("enc_embedding")
    enc_emb = enc_emb_layer(enc_inputs)

    # Run encoder RNN
    enc_out_and_state = enc_rnn(enc_emb)

    if not enc_is_bigru:
        # GRU returns: (outputs, state)
        enc_outputs, enc_state = enc_out_and_state
    else:
        # BiGRU returns: (outputs, f_state, b_state)
        enc_outputs = enc_out_and_state[0]
        f_state = enc_out_and_state[1]
        b_state = enc_out_and_state[2]

        # concat forward + backward state
        enc_state = tf.concat([f_state, b_state], axis=-1)

        # Some training models include projection to match decoder hidden size
        if any(l.name == "enc_state_project" for l in model.layers):
            enc_state = model.get_layer("enc_state_project")(enc_state)

    # Boolean mask for PAD locations (True for real tokens)
    enc_mask = tf.not_equal(enc_inputs, pad_id)

    # Encoder inference model
    encoder_model = tf.keras.Model(
        enc_inputs,
        [enc_outputs, enc_state, enc_mask],
        name="encoder_model",
    )

    # ---- Decoder step graph reconstruction ----
    dec_emb_layer = model.get_layer("dec_embedding")
    dec_gru_layer = model.get_layer("dec_gru")
    attn_layer = model.get_layer("bahdanau_attention")
    concat_layer = model.get_layer("concat_context")
    out_layer = model.get_layer("token_probs")  # softmax over vocab

    # Inputs for ONE decoding step
    token_in = tf.keras.Input(shape=(1,), dtype=tf.int32, name="token_in")
    enc_out_in = tf.keras.Input(shape=(max_len, hid_dim), dtype=tf.float32, name="enc_out_in")
    state_in = tf.keras.Input(shape=(dec_gru_layer.units,), dtype=tf.float32, name="state_in")
    enc_mask_in = tf.keras.Input(shape=(max_len,), dtype=tf.bool, name="enc_mask_in")

    # Embed token, run decoder GRU for one step
    dec_emb = dec_emb_layer(token_in)
    dec_out, state_out = dec_gru_layer(dec_emb, initial_state=state_in)

    # Compute attention context over encoder outputs
    context, _ = attn_layer(dec_out, enc_out_in, enc_mask=enc_mask_in)

    # Merge decoder hidden + context then predict next-token distribution
    merged = concat_layer([dec_out, context])
    probs = out_layer(merged)

    decoder_model = tf.keras.Model(
        [token_in, enc_out_in, state_in, enc_mask_in],
        [probs, state_out],
        name="decoder_step_model",
    )

    return encoder_model, decoder_model


def beam_search_decode(
    enc_input_ids,
    encoder_model,
    decoder_model,
    bos_id,
    eos_id,
    pad_id,
    unk_id,
    max_len,
    beam_width=8,
    min_len=6,
    length_alpha=0.9,
    repetition_penalty=1.15,
    no_repeat_ngram=3,
    source_anchor_bonus=0.12,
):
    """
    Beam search decoding:
    - enc_input_ids: shape (1, max_len)
    - returns list[int] token ids WITHOUT BOS/EOS
    """

    # Run encoder once
    enc_out, init_state, enc_mask = encoder_model.predict(enc_input_ids, verbose=0)

    # Each beam: (tokens_so_far, log_probability, decoder_state)
    beams = [([bos_id], 0.0, init_state)]

    # Tokens that are never allowed to be generated
    banned = {bos_id, pad_id}

    def length_norm(score, length):
        """Length normalization to avoid very short outputs."""
        return score / (((5.0 + length) / 6.0) ** length_alpha)

    def has_repeat_ngram(tokens, n):
        """Block repeating the same last n-gram earlier in the sentence."""
        if n <= 0 or len(tokens) < 2 * n:
            return False
        last = tuple(tokens[-n:])
        for i in range(len(tokens) - n):
            if tuple(tokens[i:i + n]) == last:
                return True
        return False

    # Optional: encourage using tokens seen in the source input
    src_ids = set(enc_input_ids[0].tolist())
    src_ids.discard(pad_id)
    src_ids.discard(bos_id)
    src_ids.discard(eos_id)
    src_ids.discard(unk_id)

    # Decode step-by-step up to max_len
    for step in range(max_len):
        candidates = []

        # Expand each beam
        for tokens, logp, state in beams:
            last = tokens[-1]

            # If this beam already ended with EOS, keep it
            if last == eos_id:
                candidates.append((tokens, logp, state))
                continue

            # Predict next-token distribution
            probs, next_state = decoder_model.predict(
                [np.array([[last]], dtype=np.int32), enc_out, state, enc_mask],
                verbose=0,
            )

            # Convert to log-probabilities for numerical stability
            p = probs[0, 0, :].astype(np.float64)
            log_p = np.log(p + 1e-12)

            # Block banned tokens
            for bid in banned:
                log_p[bid] = -1e9

            # Avoid UNK early in generation
            if step < 3:
                log_p[unk_id] = -1e9

            # Prevent EOS before minimum length
            if step < min_len:
                log_p[eos_id] = -1e9

            # Penalize repeating existing tokens in the beam
            if repetition_penalty and repetition_penalty > 1.0:
                for tid in set(tokens):
                    log_p[tid] -= np.log(repetition_penalty)

            # Bonus for tokens appearing in the input
            if source_anchor_bonus and source_anchor_bonus > 0:
                for tid in src_ids:
                    log_p[tid] += source_anchor_bonus

            # Take top beam_width tokens efficiently
            topk = np.argpartition(-log_p, beam_width)[:beam_width]
            topk = topk[np.argsort(-log_p[topk])]

            for wid in topk:
                if log_p[wid] <= -1e8:
                    continue
                new_tokens = tokens + [int(wid)]

                # Block repeated n-grams
                if no_repeat_ngram and no_repeat_ngram > 0 and has_repeat_ngram(new_tokens, no_repeat_ngram):
                    continue

                candidates.append((new_tokens, logp + float(log_p[wid]), next_state))

        # If nothing survived, stop
        if not candidates:
            break

        # Rank candidates by normalized score, keep top beams
        candidates.sort(key=lambda x: length_norm(x[1], len(x[0])), reverse=True)
        beams = candidates[:beam_width]

    # Best beam is first after sorting
    best_tokens, _, _ = beams[0]

    # Remove BOS
    out = best_tokens[1:]

    # Truncate at EOS if present
    if eos_id in out:
        out = out[:out.index(eos_id)]

    return out


def your_model_infer(
    *,
    text: str,
    sp: spm.SentencePieceProcessor,
    encoder_model,
    decoder_model,
    max_len: int,
    pad_id: int,
    bos_id: int,
    eos_id: int,
    unk_id: int,
):
    """
    Run your model end-to-end:
      - normalize
      - SentencePiece encode
      - pad
      - beam search decode
      - SentencePiece decode
      - apply SAME post-cleaning as gui_ours.py for fairness
    """
    text_n = normalize_text(text)

    # Add BOS/EOS around input (same as training)
    ids = [bos_id] + sp.encode(text_n, out_type=int) + [eos_id]
    enc_input = pad_post_1(ids, max_len, pad_id)

    # Decode output ids (without BOS/EOS)
    pred_ids = beam_search_decode(
        enc_input,
        encoder_model,
        decoder_model,
        bos_id=bos_id,
        eos_id=eos_id,
        pad_id=pad_id,
        unk_id=unk_id,
        max_len=max_len,
    )

    out = sp.decode(pred_ids)

    # --- Post-cleaning from your GUI ---
    out = re.sub(r"\bis is\b", "is", out)

    # Small heuristic pronoun fix (copied from gui_ours.py)
    if re.search(r"\bstudents\b|\bpeople\b", text_n) and re.search(r"\bi\b|\bmy\b", out):
        out = re.sub(r"\bi\b", "they", out)
        out = re.sub(r"\bmy\b", "their", out)
        out = re.sub(r"\bme\b", "them", out)

    return out


# =============================
# Metrics (loaded once globally)
# =============================
# load() downloads / prepares metric modules once, then reuse them
_sacrebleu = evaluate.load("sacrebleu")
_rouge = evaluate.load("rouge")
_bertscore = evaluate.load("bertscore")


def compute_metrics_single(pred: str, ref: str) -> dict:
    """
    Compute metrics for ONE prediction vs ONE reference:
      - BLEU (sacrebleu)
      - ROUGE-L
      - BERTScore F1
    """
    bleu = _sacrebleu.compute(predictions=[pred], references=[[ref]])["score"]
    rouge_res = _rouge.compute(predictions=[pred], references=[ref])
    bs = _bertscore.compute(predictions=[pred], references=[ref], lang="en")
    return {
        "BLEU": float(bleu),
        "ROUGE_L": float(rouge_res["rougeL"]),
        "BERTScore_F1": float(bs["f1"][0]),
    }


def pick_best_bart_candidate(cands, source_text: str, ref_text: str):
    """
    Select best BART candidate output.

    If reference exists:
      - compute metrics vs reference, pick highest BERTScore F1

    If no reference:
      - pick meaning-preserving but not copy:
          score = sim(input) - 0.25*copy(input)
        where:
          sim  = BERTScore F1(candidate, input)
          copy = ROUGE-L(candidate, input)
    """
    if isinstance(cands, str):
        cands = [cands]

    cands = [c.strip() for c in cands if str(c).strip()]
    if not cands:
        return "", None

    # Case 1: reference provided
    if str(ref_text).strip():
        ref_n = normalize_text(ref_text)
        best_c, best_m, best_score = cands[0], None, -1e9

        for c in cands:
            m = compute_metrics_single(c, ref_n)
            score = float(m["BERTScore_F1"])
            if score > best_score:
                best_score, best_c, best_m = score, c, m

        return best_c, best_m

    # Case 2: no reference -> compare to input, discourage copying
    src_n = normalize_text(source_text)
    best_c, best_score = cands[0], -1e9

    for c in cands:
        sim = float(_bertscore.compute(predictions=[c], references=[src_n], lang="en")["f1"][0])
        copy = float(_rouge.compute(predictions=[c], references=[src_n])["rougeL"])
        score = sim - 0.25 * copy
        if score > best_score:
            best_score, best_c = score, c

    return best_c, None


# =============================
# GUI App
# =============================
class CompareGUI(tk.Tk):
    """
    Tkinter app that:
      - takes input sentence
      - optional reference
      - runs both models in a background thread
      - shows outputs + speed + metrics/winner
    """

    def __init__(self):
        super().__init__()
        self.title("Compare Paraphrasers (Your Model vs BART)")
        self.geometry("1050x760")
        self.minsize(1050, 760)

        # status label variable
        self.status_var = tk.StringVar(value="Loading models...")

        try:
            # Load meta (max_len and token IDs)
            meta = load_json(META_PATH)
            self.max_len = int(meta["MAX_LEN"])
            self.pad_id = int(meta["pad_id"])
            self.bos_id = int(meta["bos_id"])
            self.eos_id = int(meta["eos_id"])
            self.unk_id = int(meta["unk_id"])

            # Load SentencePiece tokenizer
            self.sp = spm.SentencePieceProcessor()
            self.sp.load(str(SPM_MODEL))

            # Load your trained Keras model
            self.your_model = tf.keras.models.load_model(
                CKPT_PATH,
                compile=False,
                custom_objects={"BahdanauAttention": BahdanauAttention},
            )

            # Build encoder/decoder inference models
            self.encoder_model, self.decoder_model = build_inference_models_from_training(
                self.your_model, self.max_len, self.pad_id
            )

            # Load BART paraphraser
            self.bart = BartParaphraser(BartConfig(device=None))

        except Exception as e:
            messagebox.showerror("Startup error", str(e))
            self.destroy()
            return

        self._build_ui()
        self.status_var.set("Ready.")

    def _build_ui(self):
        """Build all UI widgets."""
        root = ttk.Frame(self, padding=12)
        root.pack(fill="both", expand=True)

        # Input
        ttk.Label(root, text="Input sentence:", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        self.input_text = tk.Text(root, height=4, wrap="word")
        self.input_text.pack(fill="x", pady=(6, 10))

        # Optional reference
        ttk.Label(root, text="Optional reference (for metrics):", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.ref_text = tk.Text(root, height=3, wrap="word")
        self.ref_text.pack(fill="x", pady=(6, 10))

        # Buttons row
        controls = ttk.Frame(root)
        controls.pack(fill="x", pady=(0, 10))
        ttk.Button(controls, text="Run Comparison", command=self.on_run).pack(side="left")
        ttk.Button(controls, text="Clear", command=self.on_clear).pack(side="left", padx=(10, 0))

        # Output boxes
        out_frame = ttk.Frame(root)
        out_frame.pack(fill="both", expand=True)

        left = ttk.LabelFrame(out_frame, text="Your Model Output")
        right = ttk.LabelFrame(out_frame, text="BART Output (Best)")
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))
        right.pack(side="left", fill="both", expand=True, padx=(8, 0))

        self.out_your = tk.Text(left, height=10, wrap="word")
        self.out_bart = tk.Text(right, height=10, wrap="word")
        self.out_your.pack(fill="both", expand=True, padx=8, pady=(8, 6))
        self.out_bart.pack(fill="both", expand=True, padx=8, pady=(8, 6))

        # Metrics box
        ttk.Label(root, text="Metrics + Winner:", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(6, 0))
        self.metrics_box = tk.Text(root, height=10, wrap="word")
        self.metrics_box.pack(fill="x", pady=(6, 8))
        self.metrics_box.insert("1.0", "Provide a reference to compute BLEU / ROUGE-L / BERTScore.\n")
        self.metrics_box.config(state="disabled")

        # Status label
        ttk.Label(root, textvariable=self.status_var).pack(anchor="w")

    def on_clear(self):
        """Clear UI fields."""
        self.input_text.delete("1.0", "end")
        self.ref_text.delete("1.0", "end")
        self.out_your.delete("1.0", "end")
        self.out_bart.delete("1.0", "end")

        self.metrics_box.config(state="normal")
        self.metrics_box.delete("1.0", "end")
        self.metrics_box.insert("1.0", "Provide a reference to compute BLEU / ROUGE-L / BERTScore.\n")
        self.metrics_box.config(state="disabled")

        self.status_var.set("Ready.")

    def on_run(self):
        """
        Trigger comparison:
          - read input + ref
          - start a background thread to run models
          - UI stays responsive
        """
        text = self.input_text.get("1.0", "end").strip()
        if not text:
            messagebox.showwarning("Empty input", "Type a sentence first.")
            return

        ref = self.ref_text.get("1.0", "end").strip()

        self.status_var.set("Running...")
        self.out_your.delete("1.0", "end")
        self.out_bart.delete("1.0", "end")

        self.metrics_box.config(state="normal")
        self.metrics_box.delete("1.0", "end")
        self.metrics_box.config(state="disabled")

        threading.Thread(target=self._run_models, args=(text, ref), daemon=True).start()

    def _set_results(self, out_your: str, out_bart: str, metrics_text: str, status_text: str):
        """Update text widgets safely on the main thread."""
        self.out_your.delete("1.0", "end")
        self.out_bart.delete("1.0", "end")
        self.out_your.insert("1.0", out_your)
        self.out_bart.insert("1.0", out_bart)

        self.metrics_box.config(state="normal")
        self.metrics_box.delete("1.0", "end")
        self.metrics_box.insert("1.0", metrics_text)
        self.metrics_box.config(state="disabled")

        self.status_var.set(status_text)

    def _show_error(self, msg: str):
        """Show error popup safely on main thread."""
        self.status_var.set("Error.")
        messagebox.showerror("Error", msg)

    def _run_models(self, text: str, ref: str):
        """
        Background thread:
          1) run your model + time it
          2) run BART (3 candidates) + time it
          3) pick best BART candidate
          4) compute metrics if reference is provided
          5) send results to UI using self.after(...)
        """
        try:
            # ---------------------
            # Your model (timed)
            # ---------------------
            t0 = time.perf_counter()

            out_your = your_model_infer(
                text=text,
                sp=self.sp,
                encoder_model=self.encoder_model,
                decoder_model=self.decoder_model,
                max_len=self.max_len,
                pad_id=self.pad_id,
                bos_id=self.bos_id,
                eos_id=self.eos_id,
                unk_id=self.unk_id,
            )

            t1 = time.perf_counter()
            your_ms = (t1 - t0) * 1000.0

            # ---------------------
            # BART (timed)
            # ---------------------
            t2 = time.perf_counter()

            # Generate multiple candidates then pick "best"
            bart_candidates = self.bart.paraphrase(
                text,
                return_k=3,
                max_len=64,
                min_len=5,
                no_repeat_ngram_size=3,
                repetition_penalty=1.05,
                do_sample=True,
                top_p=0.92,
                temperature=1.05,
                num_beams=1,
            )

            t3 = time.perf_counter()
            bart_ms = (t3 - t2) * 1000.0

            # Pick best candidate based on reference (if provided)
            best_bart, best_bart_metrics = pick_best_bart_candidate(
                bart_candidates, source_text=text, ref_text=ref
            )
            out_bart = best_bart

            # ---------------------
            # Metrics + Winner table
            # ---------------------
            if ref.strip():
                ref_n = normalize_text(ref)

                m_your = compute_metrics_single(out_your, ref_n)
                m_bart = best_bart_metrics if best_bart_metrics is not None else compute_metrics_single(out_bart, ref_n)

                def winner(yv: float, bv: float) -> str:
                    """Return which model wins this metric."""
                    if abs(yv - bv) < 1e-12:
                        return "Tie"
                    return "Your model" if yv > bv else "BART"

                rows = [
                    ("BLEU", m_your["BLEU"], m_bart["BLEU"]),
                    ("ROUGE-L", m_your["ROUGE_L"], m_bart["ROUGE_L"]),
                    ("BERTScore F1", m_your["BERTScore_F1"], m_bart["BERTScore_F1"]),
                ]

                lines = []
                lines.append("Reference:")
                lines.append(ref)
                lines.append("")
                lines.append("Speed (ms):")
                lines.append(f"  Your model: {your_ms:.1f} ms")
                lines.append(f"  BART     : {bart_ms:.1f} ms")
                lines.append("")
                lines.append("BART (best candidate shown):")
                lines.append(out_bart)
                lines.append("")
                lines.append("Metric comparison (higher is better):")
                lines.append(f"{'Metric':<14} {'Your model':>12} {'BART(best)':>12} {'Winner':>10}")
                lines.append("-" * 56)

                for name, yv, bv in rows:
                    lines.append(f"{name:<14} {yv:>12.4f} {bv:>12.4f} {winner(yv, bv):>10}")

                wins_your = sum(1 for _, yv, bv in rows if yv > bv)
                wins_bart = sum(1 for _, yv, bv in rows if bv > yv)

                lines.append("-" * 56)
                lines.append(f"Wins: Your model={wins_your}, BART={wins_bart}")

                metrics_text = "\n".join(lines)
            else:
                metrics_text = (
                    "No reference provided.\n"
                    f"Speed (ms): Your model={your_ms:.1f} ms, BART={bart_ms:.1f} ms\n\n"
                    "Tip: paste a reference paraphrase to compute BLEU/ROUGE/BERTScore and show winners.\n"
                )

            # Update UI safely on main thread
            self.after(0, self._set_results, out_your, out_bart, metrics_text, "Done.")

        except Exception as e:
            # Update UI safely on main thread
            self.after(0, self._show_error, str(e))


if __name__ == "__main__":
    CompareGUI().mainloop()
