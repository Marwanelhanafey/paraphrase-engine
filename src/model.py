# src/model.py
import tensorflow as tf
from tensorflow.keras import layers, Model, Input


class BahdanauAttention(layers.Layer):
    """
    Bahdanau (additive) attention:
    - dec_outputs: (B, Tq, Hdec)
    - enc_outputs: (B, Tv, Henc)
    - enc_mask   : (B, Tv) bool (True=real token, False=PAD)
    """

    def __init__(self, attn_units, **kwargs):
        super().__init__(**kwargs)
        self.attn_units = attn_units

        # Linear projections for encoder + decoder hidden states
        self.W1 = layers.Dense(attn_units, use_bias=False)
        self.W2 = layers.Dense(attn_units, use_bias=False)

        # Converts "energy" to a single scalar score per encoder position
        self.V = layers.Dense(1, use_bias=False)

    def call(self, dec_outputs, enc_outputs, enc_mask=None):
        # Project encoder and decoder
        # enc: (B, Tv, A) -> (B, 1, Tv, A)
        # dec: (B, Tq, A) -> (B, Tq, 1, A)
        w1 = tf.expand_dims(self.W1(enc_outputs), axis=1)
        w2 = tf.expand_dims(self.W2(dec_outputs), axis=2)

        # energy score: (B, Tq, Tv)
        score = tf.squeeze(self.V(tf.nn.tanh(w1 + w2)), axis=-1)

        # Mask padding positions so attention ignores them
        if enc_mask is not None:
            enc_mask = tf.expand_dims(tf.cast(enc_mask, tf.float32), axis=1)  # (B,1,Tv)
            score = score + (1.0 - enc_mask) * (-1e9)

        # Attention weights + weighted sum (context)
        attn_weights = tf.nn.softmax(score, axis=-1)          # (B,Tq,Tv)
        context = tf.matmul(attn_weights, enc_outputs)        # (B,Tq,Henc)

        return context, attn_weights

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"attn_units": self.attn_units})
        return cfg


def _embedding(vocab_size: int, emb_dim: int, name: str):
    # mask_zero=False because you handle masking manually using pad_id
    return layers.Embedding(
        input_dim=vocab_size,
        output_dim=emb_dim,
        mask_zero=False,
        name=name,
    )


def build_seq2seq_bigru_bahdanau(
    vocab_size: int,
    max_len: int,
    pad_id: int,
    emb_dim: int = 256,
    hid_dim: int = 256,   # per direction for BiGRU
    dropout: float = 0.3,
):
    # -----------------
    # Encoder
    # -----------------
    enc_inputs = Input(shape=(max_len,), name="encoder_inputs")
    enc_emb = _embedding(vocab_size, emb_dim, "enc_embedding")(enc_inputs)

    enc_bigru = layers.Bidirectional(
        layers.GRU(
            hid_dim,
            return_sequences=True,
            return_state=True,
            dropout=dropout,
            name="enc_gru_cell",
        ),
        name="enc_bigru",
    )

    # enc_out: (B, Tv, 2*hid_dim), f_state/b_state: (B, hid_dim)
    enc_out, f_state, b_state = enc_bigru(enc_emb)

    # Merge forward/backward final states, then project to decoder hidden size
    enc_state_concat = layers.Concatenate(name="enc_state_concat")([f_state, b_state])
    enc_state = layers.Dense(hid_dim, activation=None, name="enc_state_project")(enc_state_concat)

    # Boolean mask for padding tokens (True = real token)
    enc_mask = layers.Lambda(lambda x: tf.not_equal(x, pad_id), name="enc_mask")(enc_inputs)

    # -----------------
    # Decoder
    # -----------------
    dec_inputs = Input(shape=(max_len - 1,), name="decoder_inputs")
    dec_emb = _embedding(vocab_size, emb_dim, "dec_embedding")(dec_inputs)

    dec_gru = layers.GRU(
        hid_dim,
        return_sequences=True,
        return_state=True,
        dropout=dropout,
        name="dec_gru",
    )

    # Teacher forcing decoder outputs
    dec_out, _ = dec_gru(dec_emb, initial_state=enc_state)

    # -----------------
    # Attention + Output
    # -----------------
    attn = BahdanauAttention(attn_units=hid_dim, name="bahdanau_attention")
    context, _ = attn(dec_out, enc_out, enc_mask=enc_mask)

    merged = layers.Concatenate(name="concat_context")([dec_out, context])
    token_probs = layers.Dense(vocab_size, activation="softmax", name="token_probs")(merged)

    return Model([enc_inputs, dec_inputs], token_probs, name="seq2seq_bigru_bahdanau")


def build_seq2seq_gru_bahdanau(
    vocab_size: int,
    max_len: int,
    pad_id: int,
    emb_dim: int = 256,
    hid_dim: int = 256,
    dropout: float = 0.3,
):
    """
    Same as above, but with a single-direction GRU encoder.
    Keeps layer names stable for backward compatibility.
    """
    # -----------------
    # Encoder
    # -----------------
    enc_inputs = Input(shape=(max_len,), name="encoder_inputs")
    enc_emb = _embedding(vocab_size, emb_dim, "enc_embedding")(enc_inputs)

    enc_gru = layers.GRU(
        hid_dim,
        return_sequences=True,
        return_state=True,
        dropout=dropout,
        name="enc_gru",
    )
    enc_out, enc_state = enc_gru(enc_emb)

    enc_mask = layers.Lambda(lambda x: tf.not_equal(x, pad_id), name="enc_mask")(enc_inputs)

    # -----------------
    # Decoder
    # -----------------
    dec_inputs = Input(shape=(max_len - 1,), name="decoder_inputs")
    dec_emb = _embedding(vocab_size, emb_dim, "dec_embedding")(dec_inputs)

    dec_gru = layers.GRU(
        hid_dim,
        return_sequences=True,
        return_state=True,
        dropout=dropout,
        name="dec_gru",
    )
    dec_out, _ = dec_gru(dec_emb, initial_state=enc_state)

    # -----------------
    # Attention + Output
    # -----------------
    attn = BahdanauAttention(attn_units=hid_dim, name="bahdanau_attention")
    context, _ = attn(dec_out, enc_out, enc_mask=enc_mask)

    merged = layers.Concatenate(name="concat_context")([dec_out, context])
    token_probs = layers.Dense(vocab_size, activation="softmax", name="token_probs")(merged)

    return Model([enc_inputs, dec_inputs], token_probs, name="seq2seq_gru_bahdanau")
