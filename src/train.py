# src/train.py
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

# We train the BiGRU + Bahdanau Attention architecture (matches your checkpoints)
from model import build_seq2seq_bigru_bahdanau


# -----------------------------
# Paths
# -----------------------------
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"

CKPT_DIR = OUT_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

X_PATH = OUT_DIR / "X.npy"         # encoder inputs (token ids)
Y_PATH = OUT_DIR / "Y.npy"         # target outputs (token ids)
META_PATH = OUT_DIR / "meta.json"  # tokenizer + ids + MAX_LEN


# -----------------------------
# Small helpers
# -----------------------------
def load_json(path: Path):
    """Read meta.json produced by preprocess.py."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# -----------------------------
# Loss / metric that ignore PAD tokens
# -----------------------------
def masked_sparse_ce_loss(pad_id: int):
    """
    Sparse categorical cross-entropy, but computed only on non-PAD positions.
    This prevents PAD tokens from dominating the loss.
    """
    def _loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.int32)

        # loss per time-step: (B, T)
        loss = tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred)

        # mask: 1 for real tokens, 0 for PAD
        mask = tf.cast(tf.not_equal(y_true, pad_id), tf.float32)

        # ignore PAD losses
        loss = loss * mask

        # average over real tokens only
        return tf.reduce_sum(loss) / tf.reduce_sum(mask)

    return _loss


def masked_accuracy(pad_id: int):
    """
    Token accuracy computed only on non-PAD positions.
    """
    def _acc(y_true, y_pred):
        y_true = tf.cast(y_true, tf.int32)

        # predicted token ids: (B, T)
        pred_ids = tf.argmax(y_pred, axis=-1, output_type=tf.int32)

        # correct per position: (B, T)
        matches = tf.cast(tf.equal(y_true, pred_ids), tf.float32)

        # mask: 1 for real tokens, 0 for PAD
        mask = tf.cast(tf.not_equal(y_true, pad_id), tf.float32)

        # average over real tokens only
        return tf.reduce_sum(matches * mask) / tf.reduce_sum(mask)

    return _acc


# -----------------------------
# Training
# -----------------------------
def main():
    # Allow TensorFlow to grow GPU memory gradually (avoids allocating all VRAM)
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    print("GPUs:", gpus)

    # Load preprocessed arrays created by preprocess.py
    print("Loading preprocessed data from outputs/ ...")
    X = np.load(X_PATH).astype("int32")
    Y = np.load(Y_PATH).astype("int32")
    meta = load_json(META_PATH)

    max_len = int(meta["MAX_LEN"])
    vocab_size = int(meta["vocab_size"])
    pad_id = int(meta["pad_id"])

    print("X:", X.shape, "Y:", Y.shape)
    print("max_len:", max_len, "vocab_size:", vocab_size, "pad_id:", pad_id)

    # Teacher forcing setup:
    # decoder_in  = [BOS, ..., token_{t-1}]
    # decoder_out = [..., token_t, EOS]
    decoder_in = Y[:, :-1]
    decoder_out = Y[:, 1:]

    # Train/val split (keeps pairs aligned)
    X_train, X_val, d_in_train, d_in_val, d_out_train, d_out_val = train_test_split(
        X, decoder_in, decoder_out, test_size=0.1, random_state=42
    )

    # Build tf.data pipelines (shuffle only training)
    BATCH = 32
    train_ds = (
        tf.data.Dataset.from_tensor_slices(((X_train, d_in_train), d_out_train))
        .shuffle(20000)
        .batch(BATCH)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices(((X_val, d_in_val), d_out_val))
        .batch(BATCH)
        .prefetch(tf.data.AUTOTUNE)
    )

    # Build the model architecture
    model = build_seq2seq_bigru_bahdanau(
        vocab_size=vocab_size,
        max_len=max_len,
        pad_id=pad_id,
        emb_dim=256,
        hid_dim=256,
        dropout=0.3,
    )
    model.summary()

    # Optimizer
    optimizer = tf.keras.optimizers.Adam(1e-3)

    # Compile with PAD-masked loss + accuracy
    model.compile(
        optimizer=optimizer,
        loss=masked_sparse_ce_loss(pad_id),
        metrics=[masked_accuracy(pad_id)],
    )

    # Save best model according to validation loss
    ckpt_path = CKPT_DIR / "best_model.keras"
    ckpt_cb = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(ckpt_path),
        save_best_only=True,
        monitor="val_loss",
        mode="min",
        verbose=1,
    )

    # Training callbacks:
    # - ReduceLR when val_loss plateaus
    # - Early stop when no improvement, and restore best weights
    callbacks = [
        ckpt_cb,
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=1, min_lr=1e-5, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True, verbose=1
        ),
    ]

    # Train
    model.fit(train_ds, validation_data=val_ds, epochs=20, callbacks=callbacks)

    # Save the final model (after training ends)
    final_path = CKPT_DIR / "final_model.keras"
    model.save(str(final_path))
    print("Saved final model to:", final_path)


if __name__ == "__main__":
    main()
