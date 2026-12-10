import json
import time
from pathlib import Path
from collections import Counter

import numpy as np
import tensorflow as tf
import sentencepiece as spm

import evaluate

from model import BahdanauAttention
from model_bart import BartParaphraser, BartConfig

from gui_compare import (
    normalize_text,
    pad_post_1,
    build_inference_models_from_training,
    beam_search_decode,
)


def pick(meta_dict, *keys, required=True):
    for k in keys:
        if k in meta_dict:
            return meta_dict[k]
    if required:
        raise KeyError(
            f"None of these keys exist in meta.json: {keys}\n"
            f"Available keys: {list(meta_dict.keys())}"
        )
    return None


def token_overlap_prf1(pred: str, ref: str):
    pred_tokens = pred.split()
    ref_tokens = ref.split()

    if len(pred_tokens) == 0 and len(ref_tokens) == 0:
        return 1.0, 1.0, 1.0
    if len(pred_tokens) == 0:
        return 0.0, 0.0, 0.0

    p_cnt = Counter(pred_tokens)
    r_cnt = Counter(ref_tokens)
    overlap = sum((p_cnt & r_cnt).values())

    precision = overlap / max(1, len(pred_tokens))
    recall = overlap / max(1, len(ref_tokens))
    f1 = 0.0 if (precision + recall) == 0 else (2 * precision * recall) / (precision + recall)
    return precision, recall, f1


def masked_loss_factory(pad_id: int):
    loss_obj = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False, reduction="none")

    def masked_loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.int32)
        loss = loss_obj(y_true, y_pred)
        mask = tf.cast(tf.not_equal(y_true, pad_id), tf.float32)
        loss = loss * mask
        return tf.reduce_sum(loss) / tf.reduce_sum(mask)

    return masked_loss


def masked_accuracy_factory(pad_id: int):
    def masked_accuracy(y_true, y_pred):
        y_true = tf.cast(y_true, tf.int64)
        y_hat = tf.argmax(y_pred, axis=-1, output_type=tf.int64)
        mask = tf.cast(tf.not_equal(y_true, pad_id), tf.float32)
        matches = tf.cast(tf.equal(y_true, y_hat), tf.float32) * mask
        return tf.reduce_sum(matches) / tf.reduce_sum(mask)

    return masked_accuracy


def main():
    ROOT = Path(__file__).resolve().parents[1]
    OUT_DIR = ROOT / "outputs"
    CKPT_PATH = OUT_DIR / "checkpoints" / "best_model.keras"
    META_PATH = OUT_DIR / "meta.json"
    SPM_MODEL = OUT_DIR / "spm.model"

    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    max_len = int(pick(meta, "max_len", "MAX_LEN", "maxlen", "max_length", "MAX_LENGTH"))
    pad_id  = int(pick(meta, "pad_id", "PAD_ID", "pad", "PAD"))
    bos_id  = int(pick(meta, "bos_id", "BOS_ID", "bos", "BOS"))
    eos_id  = int(pick(meta, "eos_id", "EOS_ID", "eos", "EOS"))
    unk_id  = int(pick(meta, "unk_id", "UNK_ID", "unk", "UNK"))

    sp = spm.SentencePieceProcessor()
    sp.load(str(SPM_MODEL))

    # ---- Load YOUR model (no retrain) ----
    your_model = tf.keras.models.load_model(
        str(CKPT_PATH),
        custom_objects={"BahdanauAttention": BahdanauAttention},
        compile=False,
    )
    your_model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=masked_loss_factory(pad_id),
        metrics=[masked_accuracy_factory(pad_id)],
    )

    encoder_model, decoder_model = build_inference_models_from_training(
        your_model, max_len=max_len, pad_id=pad_id
    )

    # ---- Load BART ----
    bart = BartParaphraser(BartConfig())

    # ---- Accuracy on held-out 10% ----
    X = np.load(str(OUT_DIR / "X.npy"))
    Y = np.load(str(OUT_DIR / "Y.npy"))

    decoder_in = Y[:, :-1]
    decoder_out = Y[:, 1:]

    N = X.shape[0]
    idx = np.arange(N)
    np.random.seed(42)
    np.random.shuffle(idx)
    split = int(0.9 * N)
    val_idx = idx[split:]

    x_val = X[val_idx]
    di_val = decoder_in[val_idx]
    do_val = decoder_out[val_idx]

    val_ds = tf.data.Dataset.from_tensor_slices(((x_val, di_val), do_val))
    val_ds = val_ds.batch(32).prefetch(tf.data.AUTOTUNE)

    val_loss, val_acc = your_model.evaluate(val_ds, verbose=1)

    print("\n==============================")
    print("A) YOUR MODEL (Teacher-Forcing)")
    print("==============================")
    print(f"Masked Val Loss     : {val_loss:.4f}")
    print(f"Masked Val Accuracy : {val_acc:.4f}  (token accuracy, PAD ignored)")

    # ---- Generation metrics on sample ----
    bleu = evaluate.load("bleu")
    rouge = evaluate.load("rouge")
    bertscore = evaluate.load("bertscore")

    SAMPLE_N = min(200, len(val_idx))
    sample_ids = val_idx[:SAMPLE_N]

    refs = []
    your_preds = []
    bart_preds = []

    your_times = []
    bart_times = []

    for i in sample_ids:
        src_ids = [t for t in X[i].tolist() if t != pad_id]
        ref_ids = [t for t in Y[i].tolist() if t != pad_id]

        src_ids = [t for t in src_ids if t not in (bos_id, eos_id)]
        ref_ids = [t for t in ref_ids if t not in (bos_id, eos_id)]

        src_text = normalize_text(sp.decode_ids(src_ids))
        ref_text = normalize_text(sp.decode_ids(ref_ids))

        # ---- YOUR model generation ----
        enc = [bos_id] + sp.encode_as_ids(src_text) + [eos_id]
        enc_in = pad_post_1(enc, max_len=max_len, pad_id=pad_id)

        t0 = time.time()
        out_ids = beam_search_decode(
            enc_in,
            encoder_model,
            decoder_model,
            bos_id=bos_id,
            eos_id=eos_id,
            pad_id=pad_id,
            unk_id=unk_id,
            max_len=max_len,
        )
        your_times.append((time.time() - t0) * 1000)

        out_ids = [t for t in out_ids if t not in (bos_id, eos_id, pad_id)]
        your_out = normalize_text(sp.decode_ids(out_ids))

        # ---- BART generation (FIXED) ----
        t0 = time.time()
        bart_result = bart.paraphrase(src_text)  # ✅ no num_return_sequences
        # Your wrapper may return either a string or a list; handle both.
        if isinstance(bart_result, list):
            bart_out = bart_result[0] if len(bart_result) > 0 else ""
        else:
            bart_out = str(bart_result)
        bart_out = normalize_text(bart_out)
        bart_times.append((time.time() - t0) * 1000)

        refs.append(ref_text)
        your_preds.append(your_out)
        bart_preds.append(bart_out)

    # ---- Metrics: YOUR ----
    your_bleu = bleu.compute(predictions=your_preds, references=[[r] for r in refs])["bleu"]
    your_rougeL = rouge.compute(predictions=your_preds, references=refs)["rougeL"]
    your_bs = bertscore.compute(predictions=your_preds, references=refs, lang="en")["f1"]
    your_bs = float(np.mean(your_bs))

    prf = [token_overlap_prf1(p, r) for p, r in zip(your_preds, refs)]
    your_p = float(np.mean([x[0] for x in prf]))
    your_r = float(np.mean([x[1] for x in prf]))
    your_f1 = float(np.mean([x[2] for x in prf]))

    # ---- Metrics: BART ----
    bart_bleu = bleu.compute(predictions=bart_preds, references=[[r] for r in refs])["bleu"]
    bart_rougeL = rouge.compute(predictions=bart_preds, references=refs)["rougeL"]
    bart_bs = bertscore.compute(predictions=bart_preds, references=refs, lang="en")["f1"]
    bart_bs = float(np.mean(bart_bs))

    prf_b = [token_overlap_prf1(p, r) for p, r in zip(bart_preds, refs)]
    bart_p = float(np.mean([x[0] for x in prf_b]))
    bart_r = float(np.mean([x[1] for x in prf_b]))
    bart_f1 = float(np.mean([x[2] for x in prf_b]))

    print("\n==============================")
    print(f"B) GENERATION METRICS on {SAMPLE_N} samples (val split)")
    print("==============================")

    print("\n--- YOUR MODEL ---")
    print(f"BLEU        : {your_bleu:.4f}")
    print(f"ROUGE-L     : {your_rougeL:.4f}")
    print(f"BERTScoreF1 : {your_bs:.4f}")
    print(f"Precision   : {your_p:.4f}  (token overlap)")
    print(f"Recall      : {your_r:.4f}  (token overlap)")
    print(f"F1          : {your_f1:.4f}  (token overlap)")
    print(f"Avg time    : {float(np.mean(your_times)):.2f} ms")

    print("\n--- BART ---")
    print(f"BLEU        : {bart_bleu:.4f}")
    print(f"ROUGE-L     : {bart_rougeL:.4f}")
    print(f"BERTScoreF1 : {bart_bs:.4f}")
    print(f"Precision   : {bart_p:.4f}  (token overlap)")
    print(f"Recall      : {bart_r:.4f}  (token overlap)")
    print(f"F1          : {bart_f1:.4f}  (token overlap)")
    print(f"Avg time    : {float(np.mean(bart_times)):.2f} ms")

    print("\nDone.")


if __name__ == "__main__":
    main()
