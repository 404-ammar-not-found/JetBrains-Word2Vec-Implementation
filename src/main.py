import numpy as np
from load_dataset import load_corpus
from training import train
from utility import cosine_similarity

def main():
    """This is the main function that orchestrates loading the corpus, training the model, and evaluating it qualitatively.

    Args:
        None

    Returns:
        tuple[Word2VecModel, Vocabulary]: Trained model and vocabulary.
    """

    np.random.seed(42)

    # Swap the path below for a larger file to get better vectors
    tokens = load_corpus(filepath=None)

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

    # Pairwise similarity sanity check 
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

    # Return for interactive use 
    return model, vocab


if __name__ == "__main__":
    model, vocab = main()
