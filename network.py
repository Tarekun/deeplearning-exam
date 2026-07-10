import math
from dataclasses import dataclass
import tensorflow as tf
import keras
from keras import layers
from typing import Literal

BOS_OFFSET = 1  # decoder-input vocabulary = black vocab + 1 extra id for BOS
MAX_LEN = 60
BATCH_SIZE = 64


@dataclass
class Seq2SeqConfig:
    d_model: int = 160
    num_encoder_layers: int = 5
    num_decoder_layers: int = 5
    num_heads: int = 8
    ff_mult: int = 4
    dropout_rate: float = 0.1
    activation_fn: Literal["relu", "gelu", "swish"] = "gelu"
    # Tie decoder input embedding with the output projection (transpose).
    # Standard practice; needed to stay under 6M at d_model >= 160.
    tie_target_embedding: bool = True
    # "learned": additive learned embedding added to the input, plain attention.
    # "rope"   : no additive embedding; query/key rotated inside every
    #            attention layer (encoder/decoder self-attn + cross-attn).
    # "alibi"  : no additive embedding; a fixed per-head linear distance
    #            penalty is added to the attention logits instead.
    pos_encoding: Literal["learned", "rope", "alibi"] = "learned"


@keras.utils.register_keras_serializable(package="chess")
class KeyPaddingMask(layers.Layer):
    """(B, T) ids -> (B, 1, T) mask: True = real (non-pad) KEY position.

    A registered layer (not a Lambda) so the saved .keras file deserializes
    in a fresh Colab session — required for the gdown deliverable."""

    def call(self, token_ids):
        return tf.not_equal(token_ids, PADDING_TOKEN)[:, tf.newaxis, :]


@keras.utils.register_keras_serializable(package="chess")
class LearnedPositionalEncoding(layers.Layer):
    def __init__(self, max_len, d_model, **kwargs):
        super().__init__(**kwargs)
        self.max_len, self.d_model = max_len, d_model
        self.pos_embedding = layers.Embedding(max_len, d_model)

    def build(self, input_shape):
        self.pos_embedding.build((self.max_len,))

    def call(self, x):
        return x + self.pos_embedding(tf.range(self.max_len))

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"max_len": self.max_len, "d_model": self.d_model})
        return cfg


@keras.utils.register_keras_serializable(package="chess")
class RotaryMultiHeadAttention(layers.MultiHeadAttention):
    """MultiHeadAttention with RoPE applied to query/key instead of an
    additive positional encoding.

    Rotating query position m and key position n by an angle proportional
    to their index makes their dot product depend only on (m - n), so no
    position information needs to be added to the token embeddings."""

    def __init__(self, *args, rope_max_wavelength=10000.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.rope_max_wavelength = rope_max_wavelength
        if self._key_dim % 2 != 0:
            raise ValueError(f"RoPE requires an even key_dim, got {self._key_dim}")

    def _rotate(self, x):
        # x: (B, T, N, H) projected per-head query/key
        H, T = x.shape[-1], tf.shape(x)[1]
        inv_freq = 1.0 / (self.rope_max_wavelength **
                          (tf.range(0, H, 2, dtype="float32") / H))
        angles = tf.einsum("t,d->td", tf.cast(tf.range(T), "float32"), inv_freq)  # (T, H/2)
        cos = tf.concat([tf.cos(angles), tf.cos(angles)], axis=-1)[tf.newaxis, :, tf.newaxis, :]
        sin = tf.concat([tf.sin(angles), tf.sin(angles)], axis=-1)[tf.newaxis, :, tf.newaxis, :]
        x1, x2 = tf.split(x, 2, axis=-1)
        rotated_half = tf.concat([-x2, x1], axis=-1)
        return x * cos + rotated_half * sin

    def _compute_attention(self, query, key, value, attention_mask=None, training=None,
                           return_attention_scores=False, use_causal_mask=False):
        return super()._compute_attention(
            self._rotate(query), self._rotate(key), value, attention_mask,
            training, return_attention_scores, use_causal_mask=use_causal_mask)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"rope_max_wavelength": self.rope_max_wavelength})
        return cfg


@keras.utils.register_keras_serializable(package="chess")
class ALiBiMultiHeadAttention(layers.MultiHeadAttention):
    """MultiHeadAttention with ALiBi in place of an additive positional
    encoding: a fixed, per-head linear penalty on query/key distance is
    added to the attention logits before the softmax.

    `causal=True` uses the backward-only distance (i - j), matching a
    causal decoder self-attention layer; `causal=False` uses the symmetric
    distance |i - j|, for bidirectional encoder self-attention and for
    cross-attention (query and key come from different sequences)."""

    def __init__(self, *args, causal=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.causal = causal

    @staticmethod
    def _slopes(num_heads):
        def powers_of_two_slopes(n):
            start = 2.0 ** (-8.0 / n)
            return [start * (start ** i) for i in range(n)]
        if math.log2(num_heads).is_integer():
            return powers_of_two_slopes(num_heads)
        # non-power-of-2 head counts: interpolate per the ALiBi paper appendix.
        lower = 2 ** math.floor(math.log2(num_heads))
        extra = powers_of_two_slopes(2 * lower)[0::2][: num_heads - lower]
        return powers_of_two_slopes(lower) + extra

    def _bias(self, T, S):
        q_pos = tf.cast(tf.range(T), "float32")[:, tf.newaxis]  # (T, 1)
        k_pos = tf.cast(tf.range(S), "float32")[tf.newaxis, :]  # (1, S)
        distance = (q_pos - k_pos) if self.causal else tf.abs(q_pos - k_pos)
        slopes = tf.constant(self._slopes(self.num_heads), dtype="float32")
        bias = -slopes[:, tf.newaxis, tf.newaxis] * distance[tf.newaxis, :, :]  # (N, T, S)
        return bias[tf.newaxis, :, :, :]  # (1, N, T, S) broadcasts over batch

    def _compute_attention(self, query, key, value, attention_mask=None, training=None,
                           return_attention_scores=False, use_causal_mask=False):
        if use_causal_mask:
            causal_mask = self._compute_causal_mask(query, value)
            attention_mask = (causal_mask if attention_mask is None else
                              tf.logical_and(tf.cast(attention_mask, "bool"), causal_mask))
        query = query * tf.cast(self._inverse_sqrt_key_dim, query.dtype)
        attention_scores = tf.einsum(self._dot_product_equation, key, query)
        attention_scores += self._bias(tf.shape(attention_scores)[-2], tf.shape(attention_scores)[-1])
        attention_scores = self._masked_softmax(attention_scores, attention_mask)
        final_scores = (self._dropout_layer(attention_scores, training=training)
                        if self._dropout > 0.0 else attention_scores)
        attention_output = tf.einsum(self._combine_equation, final_scores, value)
        return attention_output, attention_scores

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"causal": self.causal})
        return cfg


def _make_attention(pos_encoding, num_heads, key_dim, dropout_rate, causal=False):
    if pos_encoding == "rope":
        return RotaryMultiHeadAttention(num_heads=num_heads, key_dim=key_dim, dropout=dropout_rate)
    if pos_encoding == "alibi":
        return ALiBiMultiHeadAttention(num_heads=num_heads, key_dim=key_dim,
                                       dropout=dropout_rate, causal=causal)
    return layers.MultiHeadAttention(num_heads=num_heads, key_dim=key_dim, dropout=dropout_rate)


@keras.utils.register_keras_serializable(package="chess")
class TiedEmbedding(layers.Layer):
    """Embedding whose matrix doubles as the output projection.

    call(x, mode="embed")   : ids     (B, T)    -> vectors (B, T, d)
    call(x, mode="project") : vectors (B, T, d) -> logits  (B, T, output_vocab)

    `input_dim` exceeds `output_vocab` by one: the BOS row is embedded but
    never predicted."""

    def __init__(self, input_dim, d_model, output_vocab, **kwargs):
        super().__init__(**kwargs)
        self.input_dim, self.d_model, self.output_vocab = input_dim, d_model, output_vocab

    def build(self, input_shape):
        self.embeddings = self.add_weight(name="embeddings",
            shape=(self.input_dim, self.d_model), initializer="uniform", trainable=True)
        self.output_bias = self.add_weight(name="output_bias",
            shape=(self.output_vocab,), initializer="zeros", trainable=True)

    def call(self, x, mode="embed"):
        if mode == "embed":
            return tf.gather(self.embeddings, x)
        w = self.embeddings[: self.output_vocab]      # drop the BOS row
        return tf.matmul(x, w, transpose_b=True) + self.output_bias

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"input_dim": self.input_dim, "d_model": self.d_model,
                    "output_vocab": self.output_vocab})
        return cfg


@keras.utils.register_keras_serializable(package="chess")
class Seq2SeqEncoderBlock(layers.Layer):
    """Pre-norm bidirectional self-attention + FFN block."""

    def __init__(self, d_model, num_heads, ff_dim, dropout_rate, activation_fn,
                pos_encoding="learned", **kwargs):
        super().__init__(**kwargs)
        self.cfg = dict(d_model=d_model, num_heads=num_heads, ff_dim=ff_dim,
                        dropout_rate=dropout_rate, activation_fn=activation_fn,
                        pos_encoding=pos_encoding)
        self.attention = _make_attention(pos_encoding, num_heads, d_model // num_heads,
                                         dropout_rate, causal=False)
        self.ffn = keras.Sequential([layers.Dense(ff_dim, activation=activation_fn),
                                     layers.Dense(d_model)])
        self.norm1, self.norm2 = layers.LayerNormalization(), layers.LayerNormalization()
        self.dropout1, self.dropout2 = layers.Dropout(dropout_rate), layers.Dropout(dropout_rate)

    def call(self, x, attention_mask=None, training=False):
        a = self.attention(self.norm1(x), self.norm1(x),
                           attention_mask=attention_mask, training=training)
        x = x + self.dropout1(a, training=training)
        x = x + self.dropout2(self.ffn(self.norm2(x)), training=training)
        return x

    def get_config(self):
        cfg = super().get_config(); cfg.update(self.cfg); return cfg


@keras.utils.register_keras_serializable(package="chess")
class Seq2SeqDecoderBlock(layers.Layer):
    """Pre-norm causal self-attention + cross-attention + FFN block.

    Self-attention is causal over black history (position i sees BOS and
    black moves 1..i-1). Cross-attention sees the FULL white sequence — this
    is where the white_{i+1} -> black_i reply signal enters."""

    def __init__(self, d_model, num_heads, ff_dim, dropout_rate, activation_fn,
                pos_encoding="learned", **kwargs):
        super().__init__(**kwargs)
        self.cfg = dict(d_model=d_model, num_heads=num_heads, ff_dim=ff_dim,
                        dropout_rate=dropout_rate, activation_fn=activation_fn,
                        pos_encoding=pos_encoding)
        self.self_attention = _make_attention(pos_encoding, num_heads, d_model // num_heads,
                                              dropout_rate, causal=True)
        self.cross_attention = _make_attention(pos_encoding, num_heads, d_model // num_heads,
                                               dropout_rate, causal=False)
        self.ffn = keras.Sequential([layers.Dense(ff_dim, activation=activation_fn),
                                     layers.Dense(d_model)])
        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()
        self.norm3 = layers.LayerNormalization()
        self.dropout1 = layers.Dropout(dropout_rate)
        self.dropout2 = layers.Dropout(dropout_rate)
        self.dropout3 = layers.Dropout(dropout_rate)

    def call(self, x, enc_out, cross_attention_mask=None, training=False):
        sa_in = self.norm1(x)
        sa = self.self_attention(sa_in, sa_in, use_causal_mask=True, training=training)
        x = x + self.dropout1(sa, training=training)
        ca = self.cross_attention(self.norm2(x), enc_out,
                                  attention_mask=cross_attention_mask, training=training)
        x = x + self.dropout2(ca, training=training)
        x = x + self.dropout3(self.ffn(self.norm3(x)), training=training)
        return x

    def get_config(self):
        cfg = super().get_config(); cfg.update(self.cfg); return cfg


def build_seq2seq_model(white_vocab_size, black_vocab_size,
                        config: Seq2SeqConfig = Seq2SeqConfig(),
                        param_budget=6_000_000):
    """Returns (training_model, encoder_model, decoder_model, BOS_ID).

    The three models SHARE layers (=> weights):
      * training_model : [white_ids, black_in] -> logits   (teacher forcing)
      * encoder_model  :  white_ids            -> enc_out  (run once per game)
      * decoder_model  : [black_in, enc_out, white_ids] -> logits (AR steps
                         over the cached encoder output)"""
    c = config
    BOS_ID = black_vocab_size  # one id past the vocabulary

    white_embedding = layers.Embedding(white_vocab_size, c.d_model, name="white_embedding")
    if c.pos_encoding == "learned":
        white_pos = LearnedPositionalEncoding(MAX_LEN, c.d_model, name="white_positions")
        black_pos = LearnedPositionalEncoding(MAX_LEN, c.d_model, name="black_positions")
    else:
        # rope/alibi inject position inside attention instead of additively here.
        white_pos = layers.Identity(name="white_positions")
        black_pos = layers.Identity(name="black_positions")
    if c.tie_target_embedding:
        black_embedding = TiedEmbedding(black_vocab_size + BOS_OFFSET, c.d_model,
                                        output_vocab=black_vocab_size,
                                        name="black_embedding_tied")
        project = lambda h: black_embedding(h, mode="project")
    else:
        emb = layers.Embedding(black_vocab_size + BOS_OFFSET, c.d_model,
                               name="black_embedding")
        black_embedding = lambda x, mode="embed": emb(x)
        project = layers.Dense(black_vocab_size, name="black_logits")

    enc_blocks = [Seq2SeqEncoderBlock(c.d_model, c.num_heads, c.d_model * c.ff_mult,
                                      c.dropout_rate, c.activation_fn, c.pos_encoding,
                                      name=f"encoder_block_{i}")
                  for i in range(c.num_encoder_layers)]
    dec_blocks = [Seq2SeqDecoderBlock(c.d_model, c.num_heads, c.d_model * c.ff_mult,
                                      c.dropout_rate, c.activation_fn, c.pos_encoding,
                                      name=f"decoder_block_{i}")
                  for i in range(c.num_decoder_layers)]
    enc_final_norm = layers.LayerNormalization(name="encoder_final_norm")
    dec_final_norm = layers.LayerNormalization(name="decoder_final_norm")
    enc_dropout, dec_dropout = layers.Dropout(c.dropout_rate), layers.Dropout(c.dropout_rate)
    enc_mask_layer = KeyPaddingMask(name="enc_padding_mask")
    cross_mask_layer = KeyPaddingMask(name="cross_padding_mask")

    def run_encoder(white_ids):
        mask = enc_mask_layer(white_ids)
        x = enc_dropout(white_pos(white_embedding(white_ids)))
        for block in enc_blocks:
            x = block(x, attention_mask=mask)
        return enc_final_norm(x)

    def run_decoder(black_in, enc_out, white_ids):
        cross_mask = cross_mask_layer(white_ids)
        y = dec_dropout(black_pos(black_embedding(black_in)))
        for block in dec_blocks:
            y = block(y, enc_out, cross_attention_mask=cross_mask)
        return project(dec_final_norm(y))

    # training model (teacher forcing)
    white_ids_in = keras.Input(shape=(MAX_LEN,), dtype="int32", name="white_ids")
    black_in_in = keras.Input(shape=(MAX_LEN,), dtype="int32", name="black_in")
    training_model = keras.Model(
        [white_ids_in, black_in_in],
        run_decoder(black_in_in, run_encoder(white_ids_in), white_ids_in),
        name="white_to_black_seq2seq")

    # encoder-only sub-model (same layer objects => same weights)
    white_ids_e = keras.Input(shape=(MAX_LEN,), dtype="int32", name="white_ids")
    encoder_model = keras.Model(white_ids_e, run_encoder(white_ids_e),
                                name="seq2seq_encoder")

    # decoder over a cached encoder output
    black_in_d = keras.Input(shape=(MAX_LEN,), dtype="int32", name="black_in")
    enc_out_d = keras.Input(shape=(MAX_LEN, c.d_model), name="enc_out")
    white_ids_d = keras.Input(shape=(MAX_LEN,), dtype="int32", name="white_ids")
    decoder_model = keras.Model([black_in_d, enc_out_d, white_ids_d],
                                run_decoder(black_in_d, enc_out_d, white_ids_d),
                                name="seq2seq_decoder")

    n_params = int(sum(np.prod(v.shape) for v in training_model.trainable_variables))
    print(f"trainable params: {n_params:,}  (budget {param_budget:,})")
    assert n_params < param_budget, (
        f"{n_params:,} exceeds {param_budget:,} — reduce d_model / layers / "
        f"ff_mult, or set tie_target_embedding=True")
    return training_model, encoder_model, decoder_model, BOS_ID


# seq2seq datasets: decoder input = BOS + right-shifted target (teacher forcing)
def make_seq2seq_dataset(dataframe, bos_id, shuffle=True, batch_size=BATCH_SIZE):
    ds = tf.data.Dataset.from_tensor_slices(
        (dataframe["white"].values, dataframe["black"].values))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(dataframe), 10000), seed=42)

    def vectorize_batch(white_text, black_text):
        x = white_vectorizer(white_text)                    # (B, MAX_LEN)
        y = black_vectorizer(black_text)                    # (B, MAX_LEN)
        bos = tf.fill([tf.shape(y)[0], 1], tf.cast(bos_id, y.dtype))
        y_in = tf.concat([bos, y[:, :-1]], axis=1)          # BOS + shift right
        return (x, y_in), y

    return ds.batch(batch_size).map(vectorize_batch).prefetch(tf.data.AUTOTUNE)