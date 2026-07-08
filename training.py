from dataclasses import dataclass
import tensorflow as tf
from tensorflow import keras
from typing import Literal

PADDING_TOKEN = 0


@dataclass
class TrainConfig:
    lr: float = 1e-3
    epochs: int = 100
    patience: int = 5
    criterion: Literal["ce", "weighted_ce"] = "ce"
    monitor: Literal["val_loss", "val_masked_accuracy"] = "val_loss"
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


class LinearWarmup(keras.callbacks.Callback):
    """Ramps the optimizer's LR linearly from ~0 to `peak_lr` over the first
    `warmup_steps` training batches, then leaves the LR alone.

    Step-level (not epoch-level) because warmup is usually meant to last a
    fraction of the first epoch, not several whole epochs. Designed to hand
    off to ReduceLROnPlateau: once warmup finishes this callback goes
    dormant, so the plateau callback is free to own the LR from then on.
    """

    def __init__(self, peak_lr, warmup_steps):
        super().__init__()
        self.peak_lr = peak_lr
        self.warmup_steps = warmup_steps
        self.step = 0

    def on_train_batch_begin(self, batch, logs=None):
        if self.step >= self.warmup_steps:
            return
        self.step += 1
        self.model.optimizer.learning_rate.assign(
            self.peak_lr * self.step / self.warmup_steps
        )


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

    loss = keras.losses.SparseCategoricalCrossentropy(
        from_logits=True, ignore_class=PADDING_TOKEN
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.lr),
        loss=loss,
        metrics=[masked_accuracy(PADDING_TOKEN)],
    )

    # callbacks = [LinearWarmup(peak_lr=config.lr, warmup_steps=warmup_steps)]
    callbacks = []
    if val_ds is not None:
        mode = "min" if config.monitor == "val_loss" else "max"
        callbacks.append(
            keras.callbacks.EarlyStopping(
                monitor=config.monitor,
                mode=mode,
                patience=config.patience,
                restore_best_weights=config.restore_best_weights,
            )
        )
        callbacks.append(
            keras.callbacks.ReduceLROnPlateau(
                monitor=config.monitor,
                mode=mode,
                factor=0.5,  # worth tuning: 0.5 halves LR each time; 0.1-0.3 is more aggressive
                patience=max(1, config.patience-3),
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


# --------------------------------------------------------------------------
# Hyperparameter sweep.
#
# Unlike `train_model`, this trains every trial for a fixed, small number
# of epochs -- no early stopping -- purely to compare loss/accuracy curves
# across candidate hyperparameters before committing to a full run.
# --------------------------------------------------------------------------
def run_sweep(build_model_fn, trials, train_ds, val_ds, max_epochs=8, pad_token_id=0):
    """Train one model per trial for `max_epochs` and collect its history.

    build_model_fn(trial) -> uncompiled keras.Model
        Caller-supplied, so this file stays independent of network.py's
        exact CONFIG shape (e.g. `lambda t: build_model(W, B, L, {**CONFIG, **t})`).
    trials: list of dicts, each needs a "label" (for plotting/printing) and
        a "learning_rate" (used to compile); any other keys are whatever
        build_model_fn expects.
    """
    results = []
    for trial in trials:
        model = build_model_fn(trial)
        compile_model(
            model,
            {
                **TRAIN_CONFIG,
                "learning_rate": trial["learning_rate"],
                "pad_token_id": pad_token_id,
            },
        )

        print(f"--- sweep trial: {trial['label']} ---")
        history = model.fit(
            train_ds, validation_data=val_ds, epochs=max_epochs, verbose=2
        )

        results.append(
            {"label": trial["label"], "trial": trial, "history": history.history}
        )

    return results


def report_sweep(results, metric="loss"):
    """Plot train/val `metric` curves for every trial and print a summary.

    Returns the summary rows (one dict per trial) in case the notebook
    wants to inspect them further.
    """
    import matplotlib.pyplot as plt

    higher_is_better = "accuracy" in metric

    plt.figure(figsize=(7, 4))
    for r in results:
        h = r["history"]
        epochs = range(1, len(h[metric]) + 1)
        (line,) = plt.plot(epochs, h[metric], "--")
        plt.plot(epochs, h[f"val_{metric}"], color=line.get_color(), label=r["label"])
    plt.xlabel("epoch")
    plt.ylabel(metric)
    plt.title(f"Sweep comparison ({metric}) -- dashed = train, solid = val")
    plt.legend()
    plt.grid(True)
    plt.show()

    rows = []
    for r in results:
        h = r["history"]
        val_curve = h[f"val_{metric}"]
        best_val = max(val_curve) if higher_is_better else min(val_curve)
        best_epoch = val_curve.index(best_val)
        rows.append(
            {
                "label": r["label"],
                "final_train": h[metric][-1],
                "final_val": val_curve[-1],
                "best_val": best_val,
                # val got >5% worse than its best after the fact -- overfitting sign.
                "overfitting": (
                    (val_curve[-1] > best_val * 1.05)
                    if not higher_is_better
                    else (val_curve[-1] < best_val * 0.95)
                ),
                # best epoch was the very last one -- curve may not have plateaued.
                "still_improving": best_epoch == len(val_curve) - 1,
            }
        )

    rows.sort(key=lambda row: row["best_val"], reverse=higher_is_better)

    header = f"{'label':<24}{'final_train':>12}{'final_val':>12}{'best_val':>12}"
    print(header)
    for row in rows:
        print(
            f"{row['label']:<24}{row['final_train']:>12.4f}{row['final_val']:>12.4f}{row['best_val']:>12.4f}"
        )

    print(
        f"\nBest by {metric}: {rows[0]['label']} (best_val={rows[0]['best_val']:.4f})"
    )
    for row in rows:
        if row["overfitting"]:
            print(
                f"  - {row['label']}: val {metric} worsened after its best epoch -- watch for overfitting."
            )
        if row["still_improving"]:
            print(
                f"  - {row['label']}: still improving at the last epoch -- try more epochs before ruling it out."
            )

    return rows


# --------------------------------------------------------------------------
# Quick sanity check on synthetic data: confirms compile/fit/early-stopping
# and the sweep utilities work end to end without needing the real chess
# dataset.
# --------------------------------------------------------------------------
def main():
    from network import build_model, CONFIG

    white_vocab_size, black_vocab_size, max_len = 4363, 5115, 60

    def random_dataset(n):
        x = tf.random.uniform(
            (n, max_len), minval=0, maxval=white_vocab_size, dtype=tf.int32
        )
        y = tf.random.uniform(
            (n, max_len), minval=0, maxval=black_vocab_size, dtype=tf.int32
        )
        return tf.data.Dataset.from_tensor_slices((x, y)).batch(32)

    train_ds = random_dataset(256)
    val_ds = random_dataset(64)

    model = build_model(white_vocab_size, black_vocab_size, max_len)
    config = dict(TRAIN_CONFIG, epochs=3, patience=1)
    history = train_model(model, train_ds, val_ds, config=config)
    print("Ran epochs:", len(history.history["loss"]))
    print("History keys:", list(history.history.keys()))

    def build_model_fn(trial):
        return build_model(
            white_vocab_size,
            black_vocab_size,
            max_len,
            {**CONFIG, "num_layers": trial["num_layers"]},
        )

    trials = [
        {"label": "1-layer, lr=1e-3", "num_layers": 1, "learning_rate": 1e-3},
        {"label": "3-layer, lr=1e-3", "num_layers": 3, "learning_rate": 1e-3},
    ]
    results = run_sweep(build_model_fn, trials, train_ds, val_ds, max_epochs=3)
    report_sweep(results, metric="loss")


if __name__ == "__main__":
    main()
