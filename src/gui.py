# src/gui.py
import re
import json
import threading
from pathlib import Path

import numpy as np
import tensorflow as tf
import sentencepiece as spm
import tkinter as tk
from tkinter import ttk, messagebox

from model import BahdanauAttention


# -----------------------------
# Paths (all outputs are produced by preprocess.py + train.py)
# -----------------------------
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
CKPT_PATH = OUT_DIR / "checkpoints" / "best_model.keras"
META_PATH = OUT_DIR / "meta.json"
SPM_MODEL = OUT_DIR / "spm.model"


# -----------------------------
# Same text normalization used everywhere (train / infer / GUI)
# -----------------------------
CONTRACTIONS = {
    "don't": "do not",
    "can't": "cannot",
    "i'm": "i am",
    "it's": "it is",
    "that's": "that is",
    "isn't": "is not",
}

def load_json(path: Path):
    """Load meta.json (MAX_LEN + special token ids)."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def normalize_text(text: str) -> str:
    """Lowercase + expand contractions + keep only safe chars."""
    text = str(text).lower().strip()
    for c, e in CONTRACTIONS.items():
        text = text.replace(c, e)
    text = re.sub(r"[^a-z0-9\s\?\']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# -----------------------------
# Inference helpers (single sentence)
# -----------------------------
def pad_post_1(seq, max_len, pad_id):
    """Pad/truncate one token-id sequence to (1, max_len)."""
    out = np.full((1, max_len), pad_id, dtype=np.int32)
    seq = seq[:max_len]
    out[0, :len(seq)] = np.array(seq, dtype=np.int32)
    return out


def build_inference_models_from_training(model, max_len, pad_id):
    """
    Builds two inference-time models from the training checkpoint:
      1) encoder_model: enc_inputs -> (enc_outputs, enc_state, enc_mask)
      2) decoder_model: one-step decoder
    Works with checkpoints having enc_gru or enc_bigru.
    """
    # Detect encoder type (GRU vs BiGRU) based on layer names saved in the checkpoint
    if any(l.name == "enc_gru" for l in model.layers):
        enc_rnn = model.get_layer("enc_gru")
        hid_dim = int(enc_rnn.units)
        enc_is_bigru = False
    elif any(l.name == "enc_bigru" for l in model.layers):
        enc_rnn = model.get_layer("enc_bigru")
        hid_dim = int(enc_rnn.forward_layer.units) + int(enc_rnn.backward_layer.units)
        enc_is_bigru = True
    else:
        raise ValueError("Encoder layer not found. Expected enc_gru or enc_bigru.")

    # -------- Encoder graph --------
    enc_inputs = model.get_layer("encoder_inputs").input
    enc_emb_layer = model.get_layer("enc_embedding")

    enc_emb = enc_emb_layer(enc_inputs)
    enc_out_and_state = enc_rnn(enc_emb)

    if not enc_is_bigru:
        # GRU returns: (enc_outputs, enc_state)
        enc_outputs, enc_state = enc_out_and_state
    else:
        # BiGRU returns: (enc_outputs, f_state, b_state)
        enc_outputs = enc_out_and_state[0]
        f_state = enc_out_and_state[1]
        b_state = enc_out_and_state[2]

        # Match training graph: concat states, then optionally project to decoder size
        enc_state = tf.concat([f_state, b_state], axis=-1)
        if any(l.name == "enc_state_project" for l in model.layers):
            enc_state = model.get_layer("enc_state_project")(enc_state)

    # Mask where True = real token, False = PAD (passed into attention)
    enc_mask = tf.not_equal(enc_inputs, pad_id)

    encoder_model = tf.keras.Model(
        enc_inputs, [enc_outputs, enc_state, enc_mask], name="encoder_model"
    )

    # -------- Decoder-step graph --------
    dec_emb_layer = model.get_layer("dec_embedding")
    dec_gru_layer = model.get_layer("dec_gru")
    attn_layer = model.get_layer("bahdanau_attention")
    concat_layer = model.get_layer("concat_context")
    out_layer = model.get_layer("token_probs")  # already softmax probs

    token_in = tf.keras.Input(shape=(1,), dtype=tf.int32, name="token_in")
    enc_out_in = tf.keras.Input(shape=(max_len, hid_dim), dtype=tf.float32, name="enc_out_in")
    state_in = tf.keras.Input(shape=(dec_gru_layer.units,), dtype=tf.float32, name="state_in")
    enc_mask_in = tf.keras.Input(shape=(max_len,), dtype=tf.bool, name="enc_mask_in")

    dec_emb = dec_emb_layer(token_in)
    dec_out, state_out = dec_gru_layer(dec_emb, initial_state=state_in)

    # Important: pass enc_mask into attention so PAD tokens are ignored
    context, _ = attn_layer(dec_out, enc_out_in, enc_mask=enc_mask_in)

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
    - keeps top 'beam_width' candidates
    - enforces min_len before EOS is allowed
    - discourages repeats (penalty + no_repeat_ngram)
    - adds a small bonus to tokens that exist in the source (anchor bonus)
    """
    enc_out, init_state, enc_mask = encoder_model.predict(enc_input_ids, verbose=0)

    beams = [([bos_id], 0.0, init_state)]
    banned = {bos_id, pad_id}

    def length_norm(score, length):
        return score / (((5.0 + length) / 6.0) ** length_alpha)

    def has_repeat_ngram(tokens, n):
        if n <= 0 or len(tokens) < 2 * n:
            return False
        last = tuple(tokens[-n:])
        for i in range(len(tokens) - n):
            if tuple(tokens[i:i + n]) == last:
                return True
        return False

    # Token ids that appear in the input (excluding special tokens)
    src_ids = set(enc_input_ids[0].tolist())
    src_ids.discard(pad_id)
    src_ids.discard(bos_id)
    src_ids.discard(eos_id)
    src_ids.discard(unk_id)

    for step in range(max_len):
        candidates = []

        for tokens, logp, state in beams:
            last = tokens[-1]

            # If sequence already ended, keep it
            if last == eos_id:
                candidates.append((tokens, logp, state))
                continue

            probs, next_state = decoder_model.predict(
                [np.array([[last]], dtype=np.int32), enc_out, state, enc_mask],
                verbose=0,
            )

            p = probs[0, 0, :].astype(np.float64)
            log_p = np.log(p + 1e-12)

            # Ban special tokens from being generated (except EOS when allowed)
            for bid in banned:
                log_p[bid] = -1e9

            # Avoid UNK early
            if step < 3:
                log_p[unk_id] = -1e9

            # Force minimum length before allowing EOS
            if step < min_len:
                log_p[eos_id] = -1e9

            # Repetition penalty (discourage reusing tokens too much)
            if repetition_penalty and repetition_penalty > 1.0:
                for tid in set(tokens):
                    log_p[tid] -= np.log(repetition_penalty)

            # Small bonus for tokens that exist in the source sentence
            if source_anchor_bonus and source_anchor_bonus > 0:
                for tid in src_ids:
                    log_p[tid] += source_anchor_bonus

            # Pick top-k next tokens
            topk = np.argpartition(-log_p, beam_width)[:beam_width]
            topk = topk[np.argsort(-log_p[topk])]

            for wid in topk:
                if log_p[wid] <= -1e8:
                    continue

                new_tokens = tokens + [int(wid)]

                # Block repeated n-grams
                if no_repeat_ngram and no_repeat_ngram > 0:
                    if has_repeat_ngram(new_tokens, no_repeat_ngram):
                        continue

                candidates.append((new_tokens, logp + float(log_p[wid]), next_state))

        if not candidates:
            break

        candidates.sort(key=lambda x: length_norm(x[1], len(x[0])), reverse=True)
        beams = candidates[:beam_width]

    best_tokens, _, _ = beams[0]
    out = best_tokens[1:]  # drop BOS
    if eos_id in out:
        out = out[:out.index(eos_id)]
    return out


# -----------------------------
# GUI
# -----------------------------
class OurModelGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Paraphrase Engine (Your Model)")
        self.geometry("900x600")
        self.minsize(900, 600)

        self.status_var = tk.StringVar(value="Loading...")

        try:
            # Ensure required files exist
            if not CKPT_PATH.exists():
                raise FileNotFoundError(f"Missing model: {CKPT_PATH}")
            if not SPM_MODEL.exists():
                raise FileNotFoundError(f"Missing tokenizer: {SPM_MODEL} (run spm_train.py)")

            # Load meta info needed for inference
            meta = load_json(META_PATH)
            self.max_len = int(meta["MAX_LEN"])
            self.pad_id = int(meta["pad_id"])
            self.bos_id = int(meta["bos_id"])
            self.eos_id = int(meta["eos_id"])
            self.unk_id = int(meta["unk_id"])

            # Load tokenizer
            self.sp = spm.SentencePieceProcessor()
            self.sp.load(str(SPM_MODEL))

            # Load trained model checkpoint
            self.model = tf.keras.models.load_model(
                CKPT_PATH,
                compile=False,
                custom_objects={"BahdanauAttention": BahdanauAttention},
            )

            # Build encoder/decoder step models for decoding
            self.encoder_model, self.decoder_model = build_inference_models_from_training(
                self.model, self.max_len, self.pad_id
            )

        except Exception as e:
            messagebox.showerror("Startup error", str(e))
            self.destroy()
            return

        self._build_ui()
        self.status_var.set("Ready.")

    def _build_ui(self):
        root = ttk.Frame(self, padding=12)
        root.pack(fill="both", expand=True)

        ttk.Label(root, text="Input sentence:", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        self.input_text = tk.Text(root, height=5, wrap="word")
        self.input_text.pack(fill="x", pady=(6, 10))

        controls = ttk.Frame(root)
        controls.pack(fill="x", pady=(0, 10))

        ttk.Label(controls, text="Beam:").pack(side="left")
        self.beam_var = tk.IntVar(value=8)
        ttk.Spinbox(
            controls, from_=1, to=20, textvariable=self.beam_var, width=6
        ).pack(side="left", padx=(6, 16))

        ttk.Label(controls, text="Min length:").pack(side="left")
        self.minlen_var = tk.IntVar(value=6)
        ttk.Spinbox(
            controls, from_=1, to=25, textvariable=self.minlen_var, width=6
        ).pack(side="left", padx=(6, 16))

        ttk.Button(controls, text="Paraphrase", command=self.on_paraphrase).pack(side="left")
        ttk.Button(controls, text="Clear", command=self.on_clear).pack(side="left", padx=(10, 0))

        ttk.Label(root, text="Output:", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(10, 0))
        self.output_text = tk.Text(root, height=12, wrap="word")
        self.output_text.pack(fill="both", expand=True, pady=(6, 8))

        ttk.Button(root, text="Copy Output", command=self.copy_output).pack(anchor="w")
        ttk.Label(root, textvariable=self.status_var).pack(anchor="w", pady=(10, 0))

    def on_clear(self):
        self.input_text.delete("1.0", "end")
        self.output_text.delete("1.0", "end")
        self.status_var.set("Ready.")

    def copy_output(self):
        text = self.output_text.get("1.0", "end").strip()
        if text:
            self.clipboard_clear()
            self.clipboard_append(text)
            self.status_var.set("Copied output.")

    def on_paraphrase(self):
        text = self.input_text.get("1.0", "end").strip()
        if not text:
            messagebox.showwarning("Empty input", "Type a sentence first.")
            return

        self.status_var.set("Generating...")
        self.output_text.delete("1.0", "end")

        # Run inference in background thread so the GUI doesn't freeze
        threading.Thread(target=self._run, args=(text,), daemon=True).start()

    def _run(self, text: str):
        try:
            text_n = normalize_text(text)

            # Tokenize: [BOS] + ids + [EOS], then pad to max_len
            ids = [self.bos_id] + self.sp.encode(text_n, out_type=int) + [self.eos_id]
            enc_input = pad_post_1(ids, self.max_len, self.pad_id)

            # Decode using beam search
            pred_ids = beam_search_decode(
                enc_input,
                self.encoder_model,
                self.decoder_model,
                bos_id=self.bos_id,
                eos_id=self.eos_id,
                pad_id=self.pad_id,
                unk_id=self.unk_id,
                max_len=self.max_len,
                beam_width=int(self.beam_var.get()),
                min_len=int(self.minlen_var.get()),
            )

            out = self.sp.decode(pred_ids)

            # Small cleanup: fix "is is"
            out = re.sub(r"\bis is\b", "is", out)

            # Pronoun stabilization rule from your inference code
            if re.search(r"\bstudents\b|\bpeople\b", text_n) and re.search(r"\bi\b|\bmy\b", out):
                out = re.sub(r"\bi\b", "they", out)
                out = re.sub(r"\bmy\b", "their", out)
                out = re.sub(r"\bme\b", "them", out)

            self.output_text.insert("1.0", out)
            self.status_var.set("Done.")

        except Exception as e:
            self.status_var.set("Error.")
            messagebox.showerror("Error", str(e))


if __name__ == "__main__":
    OurModelGUI().mainloop()
