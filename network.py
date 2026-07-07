from dataclasses import dataclass
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from typing import Literal


@dataclass
class EncoderConfig:
    # Model width. Dominant cost is EMBEDDING x VOCAB, not this -- see the
    # param breakdown printed by main(). Try 64 / 96 / 128.
    d_model: int = 128
    # Depth of the encoder stack. Try 2 / 3 / 4.
    num_layers: int = 4
    # Attention heads per layer. Must divide d_model evenly.
    num_heads: int = 4
    # Feed-forward inner width, expressed as a multiplier of d_model.
    # Try 2x (cheap) vs 4x (standard Transformer default).
    ff_mult: int = 4
    # "pre" = LayerNorm before attention/FFN (usually trains more stably).
    # "post" = LayerNorm after (original Transformer paper).
    norm_placement: Literal["pre", "post"] = "pre"
    # "learned": a trainable Embedding(max_len, d_model) added to the tokens.
    # "sinusoidal": fixed, parameter-free position signal.
    positional_encoding: Literal["learned", "sinusoidal"] = "learned"
    # "single": one Dense(black_vocab) head.
    # "mlp": Dense(d_model) + ReLU + Dense(black_vocab) -- more capacity,
    #        more params, mainly useful if the single head underfits.
    head_type: Literal["single", "mlp"] = "single"

    activation_fn: Literal["relu"] = "relu"
    dropout_rate: float = 0.1


class AddPositionalEncoding(layers.Layer):
    """Adds a per-position signal to the token embeddings.

    Kept as a single layer (rather than composing ops on symbolic tensors
    directly) so the batch dimension stays dynamic in the functional graph.
    """

    def __init__(self, max_len, d_model, mode, **kwargs):
        super().__init__(**kwargs)
        self.max_len = max_len
        self.d_model = d_model
        self.mode = mode
        if mode == "learned":
            self.pos_embedding = layers.Embedding(max_len, d_model)
        elif mode == "sinusoidal":
            self.pos_embedding = None
        else:
            raise ValueError(f"Unknown positional_encoding mode: {mode}")

    def call(self, x):
        if self.mode == "learned":
            positions = tf.range(self.max_len)
            return x + self.pos_embedding(positions)
        return x + self._sinusoidal_table()

    def _sinusoidal_table(self):
        positions = tf.range(self.max_len, dtype=tf.float32)[:, tf.newaxis]
        dims = tf.range(self.d_model, dtype=tf.float32)[tf.newaxis, :]
        angle_rates = 1.0 / tf.pow(
            10000.0, (2 * (dims // 2)) / tf.cast(self.d_model, tf.float32)
        )
        angles = positions * angle_rates
        return tf.where(
            tf.cast(tf.range(self.d_model) % 2, tf.bool),
            tf.cos(angles),
            tf.sin(angles),
        )  # (max_len, d_model), broadcasts over the batch dimension


class TransformerEncoderBlock(layers.Layer):
    """One self-attention + feed-forward block with residual connections."""

    def __init__(
        self,
        d_model,
        num_heads,
        ff_dim,
        dropout_rate,
        norm_placement,
        activation_fn,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.norm_placement = norm_placement

        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=d_model // num_heads, dropout=dropout_rate
        )
        self.ffn = keras.Sequential(
            [
                layers.Dense(ff_dim, activation=activation_fn),
                layers.Dense(d_model),
            ]
        )
        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()
        self.dropout1 = layers.Dropout(dropout_rate)
        self.dropout2 = layers.Dropout(dropout_rate)

    def call(self, x, attention_mask, training=False):
        if self.norm_placement == "pre":
            attn_in = self.norm1(x)
            attn_out = self.attention(
                attn_in, attn_in, attention_mask=attention_mask, training=training
            )
            x = x + self.dropout1(attn_out, training=training)

            ffn_in = self.norm2(x)
            ffn_out = self.ffn(ffn_in)
            x = x + self.dropout2(ffn_out, training=training)
        else:
            attn_out = self.attention(
                x, x, attention_mask=attention_mask, training=training
            )
            x = self.norm1(x + self.dropout1(attn_out, training=training))

            ffn_out = self.ffn(x)
            x = self.norm2(x + self.dropout2(ffn_out, training=training))
        return x


def build_model(
    white_vocab_size, black_vocab_size, max_len, config: EncoderConfig = EncoderConfig()
):
    def build_padding_mask(token_ids):
        """(B, T, T) mask: True where a key position may be attended to (non-pad)."""
        keep = tf.not_equal(token_ids, 0)  # (B, T), True = real token
        return keep[:, tf.newaxis, :]  # broadcasts over the query dimension

    white_ids = keras.Input(shape=(max_len,), dtype="int32", name="white_ids")
    x = layers.Embedding(white_vocab_size, config.d_model, name="white_embedding")(
        white_ids
    )
    x = AddPositionalEncoding(
        max_len,
        config.d_model,
        mode=config.positional_encoding,
        name="position_encoding",
    )(x)
    x = layers.Dropout(config.dropout_rate)(x)

    attention_mask = layers.Lambda(build_padding_mask, name="padding_mask")(white_ids)
    for i in range(config.num_layers):
        x = TransformerEncoderBlock(
            d_model=config.d_model,
            num_heads=config.num_heads,
            ff_dim=config.d_model * config.ff_mult,
            dropout_rate=config.dropout_rate,
            norm_placement=config.norm_placement,
            activation_fn=config.activation_fn,
            name=f"encoder_block_{i}",
        )(x, attention_mask=attention_mask)

    if config.head_type == "mlp":
        x = layers.Dense(
            config.d_model, activation=config.activation_fn, name="head_hidden"
        )(x)
    logits = layers.Dense(black_vocab_size, name="black_logits")(x)

    return keras.Model(
        inputs=white_ids, outputs=logits, name="white_to_black_transformer"
    )


# --------------------------------------------------------------------------
# Quick sanity check: build with the notebook's actual vocab sizes and
# report the trainable parameter count against the 6M budget.
# --------------------------------------------------------------------------
def main():
    # From the notebook's TextVectorization.adapt() output -- update if the
    # vocab changes (e.g. different max_tokens or preprocessing).
    white_vocab_size = 4363
    black_vocab_size = 5115
    max_len = 60

    model = build_model(white_vocab_size, black_vocab_size, max_len)
    model.summary()

    total_params = sum(tf.size(w).numpy() for w in model.trainable_weights)
    print(f"\nTrainable parameters: {total_params:,} (budget: 6,000,000)")
    assert (
        total_params < 6_000_000
    ), "Over the 6M parameter budget -- shrink d_model/num_layers/ff_mult."


if __name__ == "__main__":
    main()
