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

    def __init__(self, d_model, num_heads, ff_dim, dropout_rate, activation_fn, **kwargs):
        super().__init__(**kwargs)
        self.cfg = dict(d_model=d_model, num_heads=num_heads, ff_dim=ff_dim,
                        dropout_rate=dropout_rate, activation_fn=activation_fn)
        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=d_model // num_heads, dropout=dropout_rate)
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

    def __init__(self, d_model, num_heads, ff_dim, dropout_rate, activation_fn, **kwargs):
        super().__init__(**kwargs)
        self.cfg = dict(d_model=d_model, num_heads=num_heads, ff_dim=ff_dim,
                        dropout_rate=dropout_rate, activation_fn=activation_fn)
        self.self_attention = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=d_model // num_heads, dropout=dropout_rate)
        self.cross_attention = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=d_model // num_heads, dropout=dropout_rate)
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
    white_pos = LearnedPositionalEncoding(MAX_LEN, c.d_model, name="white_positions")
    black_pos = LearnedPositionalEncoding(MAX_LEN, c.d_model, name="black_positions")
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
                                      c.dropout_rate, c.activation_fn,
                                      name=f"encoder_block_{i}")
                  for i in range(c.num_encoder_layers)]
    dec_blocks = [Seq2SeqDecoderBlock(c.d_model, c.num_heads, c.d_model * c.ff_mult,
                                      c.dropout_rate, c.activation_fn,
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