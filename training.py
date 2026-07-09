from dataclasses import dataclass, fields
import tensorflow as tf
import keras
from typing import Literal
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import os
from network import *

# Token id that TextVectorization uses for padding (index 0 in the
# vocabulary is the empty string). Excluded from loss and accuracy so
# short games don't get a free ride from a mostly-padded target.
PADDING_TOKEN = 0


@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.0
    epochs: int = 100
    patience: int = 10
    criterion: Literal["ce", "weighted_ce", "survival_ce"] = "survival_ce"
    monitor: Literal["val_loss", "val_masked_accuracy", "val_survival_length"] = "val_survival_length"
    # Roll back to the best epoch's weights when stopping, rather than
    # keeping the (likely overfit) final epoch.
    restore_best_weights: bool = True



class PrefixWeightedCE(keras.losses.Loss):
    def __init__(self, pad_token_id=0, gamma=0.9, name="prefix_weighted_ce"):
        super().__init__(name=name)
        self.pad_token_id = pad_token_id
        self.gamma = gamma
        self.cce = keras.losses.SparseCategoricalCrossentropy(
            from_logits=True, reduction="none"
        )

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.int32)
        valid = tf.cast(tf.not_equal(y_true, self.pad_token_id), tf.float32)  # (B, T)

        T = tf.shape(y_true)[1]
        weights = (
            tf.pow(self.gamma, tf.range(T, dtype=tf.float32))[tf.newaxis, :] * valid
        )
        weights = weights / (
            tf.reduce_sum(weights, axis=1, keepdims=True) + 1e-8
        )  # normalize per sequence

        safe_y_true = tf.where(
            valid > 0, y_true, tf.zeros_like(y_true)
        )  # avoid invalid index at pad
        per_token_loss = self.cce(safe_y_true, y_pred)  # (B, T)
        return tf.reduce_sum(
            per_token_loss * weights, axis=1
        )  # (B,) -> Keras averages over batch

class SurvivalWeightedCE(keras.losses.Loss):
    def __init__(self, pad_token_id=0, uniform_floor=0.1, label_smoothing=0.0,
                 name="survival_weighted_ce"):
        super().__init__(name=name)
        self.pad   = pad_token_id
        self.floor = uniform_floor
        self.ls    = label_smoothing        # 0.0 => plain survival-weighted CE

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.int32)
        valid  = tf.cast(tf.not_equal(y_true, self.pad), tf.float32)          # (B, T)

        log_probs = tf.nn.log_softmax(y_pred, axis=-1)                        # (B, T, V)
        V = tf.cast(tf.shape(log_probs)[-1], tf.float32)

        safe_y    = tf.where(valid > 0, y_true, tf.zeros_like(y_true))        # (B, T)
        true_logp = tf.gather(log_probs, safe_y, batch_dims=2, axis=-1)       # (B, T) = log p(true)

        # ---- weights: HARD true-token prob, deliberately smoothing-free ----
        p_correct = tf.exp(true_logp) * valid + (1.0 - valid)                 # pads -> 1
        surv = tf.math.cumprod(p_correct, axis=1, exclusive=True)             # prod_{j<i} p_j ; w_0=1
        surv = tf.stop_gradient(surv)                                         # weights are constants
        w = (surv + self.floor) * valid

        # ---- descended term: smoothed CE (or plain CE when ls == 0) --------
        if self.ls > 0.0:
            uniform = tf.reduce_sum(log_probs, axis=-1) / V                   # (B, T)
            ce = -((1.0 - self.ls) * true_logp + self.ls * uniform)
        else:
            ce = -true_logp

        return tf.reduce_sum(ce * w) / (tf.reduce_sum(w) + 1e-8)
# --------------------------------------------------------------------------
# Loss / metric that ignore padding positions.
# --------------------------------------------------------------------------
def masked_accuracy(pad_token_id=0):
    """Per-token accuracy, excluding positions where the target is padding."""

    def metric(y_true, y_pred):
        mask = tf.cast(tf.not_equal(y_true, pad_token_id), tf.float32)
        preds = tf.cast(tf.argmax(y_pred, axis=-1), y_true.dtype)
        correct = tf.cast(tf.equal(preds, y_true), tf.float32) * mask
        return tf.reduce_sum(correct) / tf.reduce_sum(mask)

    metric.__name__ = "masked_accuracy"
    return metric

def survival_length(pad_token_id=0):
    """Mean correct-prefix length (survival AUC proxy), excluding pads."""
    def metric(y_true, y_pred):
        y_true  = tf.cast(y_true, tf.int64)
        valid   = tf.not_equal(y_true, pad_token_id)                  # (B, T)
        preds   = tf.argmax(y_pred, axis=-1)                          # (B, T)
        correct = tf.cast(tf.logical_and(tf.equal(preds, y_true), valid), tf.float32)
        run     = tf.math.cumprod(correct, axis=1)                    # 1..until first miss, then 0
        return tf.reduce_sum(run, axis=1)                             # (B,) prefix length per sample
    metric.__name__ = "survival_length"
    return metric

def train_model(
    model,
    train_ds,
    val_ds=None,
    config: TrainConfig = TrainConfig(),
    checkpoint_path=None,
):
    """Compile `model` and fit it with early stopping.

    `checkpoint_path`, if given, saves the best-so-far weights to disk on
    top of the in-memory `restore_best_weights` behaviour -- useful for
    recovering the best epoch after a Colab runtime disconnect."""

    if config.criterion =="ce":
        loss = keras.losses.SparseCategoricalCrossentropy(
            from_logits=True, ignore_class=PADDING_TOKEN
        )
    elif config.criterion == "survival_ce":
        loss = SurvivalWeightedCE(pad_token_id=PADDING_TOKEN, label_smoothing=config.label_smoothing)
    else:
        loss = PrefixWeightedCE(pad_token_id=PADDING_TOKEN)

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=config.lr, weight_decay=config.weight_decay
        ),
        loss=loss,
        metrics=[masked_accuracy(PADDING_TOKEN), survival_length(PADDING_TOKEN)],
    )

    # callbacks = [LinearWarmup(peak_lr=config.lr, warmup_steps=warmup_steps)]
    callbacks = []
    if val_ds is not None:
        mode = "min" if config.monitor == "val_loss" else "max"
        callbacks.append(
            keras.callbacks.EarlyStopping(
                monitor=config.monitor,
                mode=mode,
                # patience=config.patience,
                patience=14,
                restore_best_weights=config.restore_best_weights,
            )
        )
        callbacks.append(
            keras.callbacks.ReduceLROnPlateau(
                monitor=config.monitor,
                mode=mode,
                factor=0.5,  # worth tuning: 0.5 halves LR each time; 0.1-0.3 is more aggressive
                # patience=max(1, config.patience-3),
                patience=6,
                min_lr=1e-6,
            )
        )
        if checkpoint_path is not None:
            callbacks.append(
                keras.callbacks.ModelCheckpoint(
                    checkpoint_path,
                    monitor=config.monitor,
                    mode=mode,
                    save_best_only=True,
                    save_weights_only=False,
                )
            )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.epochs,
        callbacks=callbacks,
    )
    if checkpoint_path is not None:
        model.save(checkpoint_path)  # final save -- guarantees a file even if no val_ds/checkpoint cb fired

    return history


def sweep(config_overrides: list[tuple[str,dict]], train_ds, val_ds=None, ckpt_dir="checkpoints"):
    results = []
    for i, (label, override) in enumerate(config_overrides):
        keras.backend.clear_session()            # don't let graphs from prior runs pile up
        # if seed is not None:
        #     tf.random.set_seed(seed)             # same init across configs -> fairer comparison
        enc_names = {f.name for f in fields(Seq2SeqConfig)}
        trn_names = {f.name for f in fields(TrainConfig)}
        enc_over = {k: v for k, v in override.items() if k in enc_names}
        trn_over = {k: v for k, v in override.items() if k in trn_names}
        encoder_config = Seq2SeqConfig(**enc_over)
        train_config = TrainConfig(**trn_over)

        # model = build_model(encoder_config)
        model, s2s_encoder, s2s_decoder, BOS_ID = build_seq2seq_model(
            white_vocab_size=len(white_vectorizer.get_vocabulary()),
            black_vocab_size=len(black_vectorizer.get_vocabulary()),
            config=encoder_config
        )
        train_ds_s2s = make_seq2seq_dataset(train_df, BOS_ID, shuffle=True)
        val_ds_s2s   = make_seq2seq_dataset(val_df,   BOS_ID, shuffle=False)
        n_params = int(sum(np.prod(v.shape) for v in model.trainable_variables))

        print(f"\n{'='*70}\n[run {i+1}/{len(config_overrides)}] {label}")
        print(f"  trainable params: {n_params:,}")

        ckpt_path = os.path.join(ckpt_dir, f"run{i+1}_{label}.keras")
        # history = train_model(model, train_ds, val_ds, train_config, checkpoint_path=ckpt_path)
        history = train_model(model, train_ds_s2s, val_ds_s2s, train_config, checkpoint_path=ckpt_path)
        h = history.history

        monitor = train_config.monitor
        mode = "min" if monitor == "val_loss" else "max"
        key = monitor if monitor in h else monitor.replace("val_", "")  # fallback if no val_ds
        scores = h[key]
        best_epoch = int(np.argmin(scores) if mode == "min" else np.argmax(scores))
        best_score = float(scores[best_epoch])
        results.append({
            "override": override,
            "label": label,
            "param_count": n_params,
            "history": h,
            "monitor": monitor,
            "monitor_key": key,
            "mode": mode,
            "best_epoch": best_epoch,
            "best_score": best_score,
        })

    return results


def plot_history(history, metrics=("loss", "masked_accuracy")):
    """Plot train/val curves for a single train_model() run.

    Accepts either the History object train_model() returns or its
    `.history` dict directly. Also plots the learning-rate trace
    (log scale) if a scheduler/ReduceLROnPlateau logged one.
    """
    import matplotlib.pyplot as plt

    h = history.history if hasattr(history, "history") else history
    metrics = [m for m in metrics if m in h]
    show_lr = "learning_rate" in h

    n_plots = len(metrics) + (1 if show_lr else 0)
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 4))
    axes = [axes] if n_plots == 1 else axes

    for ax, metric in zip(axes, metrics):
        epochs = range(1, len(h[metric]) + 1)
        ax.plot(epochs, h[metric], "--", label="train")
        val_key = f"val_{metric}"
        if val_key in h:
            ax.plot(epochs, h[val_key], label="val")
        ax.set_xlabel("epoch")
        ax.set_ylabel(metric)
        ax.set_title(metric)
        ax.legend()
        ax.grid(True)

    if show_lr:
        ax = axes[-1]
        epochs = range(1, len(h["learning_rate"]) + 1)
        ax.plot(epochs, h["learning_rate"])
        ax.set_xlabel("epoch")
        ax.set_ylabel("learning_rate")
        ax.set_yscale("log")
        ax.set_title("learning rate")
        ax.grid(True)

    fig.tight_layout()
    plt.show()


def summarize_sweep(results, save_prefix=None):
    if not results:
        print("no results to summarize")
        return

    monitor = results[0]["monitor"]
    key = results[0]["monitor_key"]
    higher_better = results[0]["mode"] == "max"
    ranked = sorted(results, key=lambda r: r["best_score"], reverse=higher_better)

    # ---- ranked table -----------------------------------------------------
    print(f"\n{'='*80}")
    print(f"Ranked by best {key}  ({'higher' if higher_better else 'lower'} is better)")
    print('='*80)
    print(f"{'#':<4}{'best '+key:<22}{'epoch':<7}{'params':<12}config")
    for rank, r in enumerate(ranked, 1):
        print(f"{rank:<4}{r['best_score']:<22.4f}{r['best_epoch']+1:<7}"
              f"{r['param_count']:<12,}{r['label']}")

    # ---- overview plots ---------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # A) learning curves
    ax = axes[0]
    for r in results:
        ys = r["history"].get(key, [])
        ax.plot(range(1, len(ys) + 1), ys, marker=".", label=r["label"])
    ax.set(title=f"{key} per epoch", xlabel="epoch", ylabel=key)
    ax.legend(fontsize=6); ax.grid(alpha=0.3)

    # B) ranked best score (best on top)
    ax = axes[1]
    ax.barh(range(len(ranked)), [r["best_score"] for r in ranked])
    ax.set_yticks(range(len(ranked)))
    ax.set_yticklabels([r["label"] for r in ranked], fontsize=6)
    ax.invert_yaxis()
    ax.set(title=f"best {key}", xlabel=key); ax.grid(alpha=0.3, axis="x")

    # C) efficiency frontier: params vs score
    ax = axes[2]
    ax.scatter([r["param_count"] for r in results],
               [r["best_score"] for r in results])
    for r in results:
        ax.annotate(r["label"], (r["param_count"], r["best_score"]),
                    fontsize=6, alpha=0.7)
    ax.set(title="params vs best score", xlabel="trainable params", ylabel=key)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    if save_prefix:
        plt.savefig(f"{save_prefix}_overview.png", dpi=120, bbox_inches="tight")
    plt.show()

    # ---- marginal effect of each swept hyperparameter ---------------------
    swept_keys = sorted({k for r in results for k in r["override"]})
    printed_header = False
    for k in swept_keys:
        groups = defaultdict(list)
        for r in results:
            if k in r["override"]:
                groups[r["override"][k]].append(r["best_score"])
        if len(groups) < 2:
            continue  # only one value tried -> nothing to compare
        if not printed_header:
            print(f"\n{'='*80}\nMarginal effect per hyperparameter (mean best {key})")
            print("NOTE: confounded when several hyperparameters vary at once — "
                  "treat as a hint, not a clean ablation.\n" + '='*80)
            printed_header = True
        print(f"\n{k}:")
        for val, sc in sorted(groups.items(), key=lambda kv: np.mean(kv[1]),
                              reverse=higher_better):
            print(f"  {val!r:<12} mean={np.mean(sc):.4f}  max={np.max(sc):.4f}  (n={len(sc)})")