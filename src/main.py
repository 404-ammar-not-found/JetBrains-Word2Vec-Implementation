import numpy as np
from load_dataset import load_corpus
from training import train
from utility import cosine_similarity

def main():
    """Explaination here

    Args:
        None

    Returns:
        tuple[Word2VecModel, Vocabulary]: Trained model and vocabulary.
    """

    np.random.seed(42)

    # ── Load corpus ─────────────────────────────────────────────────────────
    # Swap the path below for a larger file (e.g. text8) to get better vectors.
    tokens = load_corpus(filepath=None)

    # ── Train ───────────────────────────────────────────────────────────────
    model, vocab = train(
        tokens,
        embed_dim=50,
        window=5,
        neg_samples = 5,
        epochs=10,
        init_lr=0.025,
        min_lr=0.0001,
        min_freq=2,
        log_every=1_000,
        subsample_t=1e-4,
    )

    # ── Qualitative evaluation ───────────────────────────────────────────────
    print("\n── Nearest neighbours (cosine similarity in W space) ──\n")
    probe_words = ["learning", "neural", "embedding", "gradient", "language"]
    for word in probe_words:
        if word not in vocab.word2id:
            print(f"  '{word}'  — not in vocabulary")
            continue
        neighbours = model.most_similar(word, vocab, topn=5)
        nstr = "  ".join(f"{w}({s:.3f})" for w, s in neighbours)
        print(f"  {word:<14} → {nstr}")

    # ── Analogy test (king − man + woman ≈ queen style) ─────────────────────
    print("\n── Vector arithmetic ──\n")
    analogies = [
        ("deep", "learning", "machine"),   # deep:learning :: machine:?
        ("words", "embedding", "neural"),
    ]
    for a, b, c in analogies:
        if any(w not in vocab.word2id for w in (a, b, c)):
            continue

        va = model.get_vector(a, vocab)
        vb = model.get_vector(b, vocab)
        vc = model.get_vector(c, vocab)

        if va is None or vb is None or vc is None:
            continue

        query = vb - va + vc
        query /= np.linalg.norm(query) + 1e-10

        w_cpu = model.get_embeddings_numpy()
        norms = np.linalg.norm(w_cpu, axis=1, keepdims=True) + 1e-10
        w_norm = w_cpu / norms

        sims = w_norm @ query
        for wid in [vocab.word2id[w] for w in (a, b, c)]:
            sims[wid] = -2

        best_id = int(np.argmax(sims))
        print(
            f"  {b} − {a} + {c}  ≈  {vocab.id2word[best_id]}"
            f"  (sim={sims[best_id]:.3f})"
        )

    # ── Pairwise similarity sanity check ────────────────────────────────────
    print("\n── Pairwise cosine similarities ──\n")
    pairs_to_check = [
        ("machine", "learning"),
        ("neural", "network"),
        ("word", "embedding"),
        ("deep", "shallow"),
    ]
    for w1, w2 in pairs_to_check:
        v1 = model.get_vector(w1, vocab)
        v2 = model.get_vector(w2, vocab)
        if v1 is None or v2 is None:
            continue
        sim = cosine_similarity(v1, v2)
        print(f"  sim({w1:>10}, {w2:<10}) = {sim:+.4f}")

    # ── Return for interactive use ───────────────────────────────────────────
    return model, vocab


if __name__ == "__main__":
    model, vocab = main()
