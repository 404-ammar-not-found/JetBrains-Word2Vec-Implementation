import time
import numpy as np
from tqdm import tqdm
from vocab import Vocabulary
from word2vec_model import Word2VecModel
from utility import build_skipgram_pairs
import matplotlib.pyplot as plt


def train(
    tokens: list[str],
    embed_dim: int = 50,
    window: int = 5,
    neg_samples: int = 5,
    epochs: int = 5,
    init_lr: float = 0.025,
    min_lr: float = 0.00005,
    min_freq: int = 2,
    batch_size: int = 2048,
    log_every: int = 5_000,
    subsample_t: float = 1e-4,
) -> tuple["Word2VecModel", "Vocabulary"]:
    """Explaination here

    Args:
        tokens (list[str]): Token sequence to train on.
        embed_dim (int): Embedding dimensionality.
        window (int): Context window size.
        neg_samples (int): Number of negatives per example.
        epochs (int): Number of passes over the data.
        init_lr (float): Initial learning rate (per-sample scale).
        min_lr (float): Minimum learning rate.
        min_freq (int): Minimum frequency for vocabulary inclusion.
        batch_size (int): Batch size for updates.
        log_every (int): How often to log training progress.
        subsample_t (float): Subsampling threshold.

    Returns:
        tuple[Word2VecModel, Vocabulary]: Trained model and vocabulary.
    """

    print("─" * 60)
    print("Building vocabulary …")
    vocab = Vocabulary(tokens, min_freq=min_freq)
    print(f"  Vocabulary size : {vocab.size:,}")
    print(f"  Total tokens    : {len(tokens):,}")

    print("Building skip-gram pairs …")
    pairs = build_skipgram_pairs(
        tokens,
        vocab,
        window=window,
        subsample_t=subsample_t,
    )

    # ── convert to (N, 2) int32 array — faster shuffle + slicing ──────────
    pairs_arr = np.array(pairs, dtype=np.int32)   # (N, 2)
    N = len(pairs_arr)

    if N == 0:
        raise ValueError("No training pairs generated. Lower min_freq or subsampling.")

    n_batches = (N + batch_size - 1) // batch_size

    print(f"  Training pairs  : {N:,}")
    print(f"  Batch size      : {batch_size:,}  →  {n_batches:,} batches/epoch")
    print("─" * 60)

    model = Word2VecModel(vocab.size, embed_dim)
    total_steps = epochs * n_batches          # steps = batches now
    step = 0
    t0 = time.time()
    losses: list[float] = []

    for epoch in tqdm(range(1, epochs + 1)):
        np.random.shuffle(pairs_arr)          # in-place, fast on ndarray
        epoch_loss = 0.0

        for batch_start in range(0, N, batch_size):
            batch = pairs_arr[batch_start : batch_start + batch_size]
            centre_ids = batch[:, 0]          # (B,)
            pos_ids    = batch[:, 1]          # (B,)
            B          = len(centre_ids)

            # ── lr schedule (per batch-step) ───────────────────────
            progress = step / max(total_steps, 1)
            # Scale learning rate by batch size (keep per-sample update magnitude)
            lr = max(init_lr * (1 - progress), min_lr)

            # ── negative sampling for whole batch at once ──────────
            # shape: (B, K)  — one row of K negatives per pair
            neg_ids = vocab.sample_negatives_batch(
                B, neg_samples, centre_ids, pos_ids
            )

            # ── forward / backward / update ────────────────────────
            loss, cache = model.forward(centre_ids, pos_ids, neg_ids)
            epoch_loss += loss
            losses.append(float(loss))

            grads = model.backward(cache)
            model.update(cache, grads, lr)

            step += 1

            if step % log_every == 0:
                processed_batches = (batch_start // batch_size) + 1
                avg_loss = epoch_loss / processed_batches
                elapsed = time.time() - t0
                pairs_ps = (step * batch_size) / elapsed
                pct = 100 * step / total_steps
                print(
                    f"  epoch {epoch}/{epochs}  "
                    f"step {step:>7,}  ({pct:5.1f}%)  "
                    f"avg_loss={avg_loss:.4f}  "
                    f"lr={lr:.5f}  "
                    f"{pairs_ps:,.0f} pairs/s"
                )

        avg = epoch_loss / n_batches
        print(
            f"  ✓ Epoch {epoch} done — mean loss: {avg:.4f}  "
            f"[{time.time() - t0:.1f}s elapsed]"
        )

    print("─" * 60)
    # ── Plot loss curve if matplotlib is available
    if losses:

        plt.figure(figsize=(6, 4))
        plt.plot(losses, linewidth=1)
        plt.xlabel("Step")
        plt.ylabel("Batch loss")
        plt.title("Training loss")
        plt.tight_layout()
        out_path = "training_loss.png"
        plt.savefig(out_path, dpi=150)
        print(f"Saved training loss plot to {out_path}")
    return model, vocab