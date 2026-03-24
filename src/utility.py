import numpy as np
from vocab import Vocabulary


def sigmoid(xp : np.lib.NDArray, x: np.ndarray | float) -> np.ndarray | float:
    """Sigmoid function with input clipping for numerical stability

    Args:
        x (np.ndarray | float): Input value or array.

    Returns:
        np.ndarray | float: Sigmoid applied elementwise.
    """
    x = xp.clip(x, -20, 20)
    return 1.0 / (1.0 + xp.exp(-x))

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors.

    Args:
        a (np.ndarray): First vector.
        b (np.ndarray): Second vector.

    Returns:
        float: Cosine similarity between `a` and `b`.
    """
    denom = np.linalg.norm(a) * np.linalg.norm(b) + 1e-10
    return float(np.dot(a, b) / denom)


def build_skipgram_pairs(
    tokens: list[str],
    vocab: Vocabulary,
    window: int = 5,
    subsample_t: float = 1e-4,
) -> list[tuple[int, int]]:
    """Build skip-gram pairs from a sequence of tokens. Could be optimised  

    Args:
        tokens (list[str]): Sequence of tokens.
        vocab (Vocabulary): Vocabulary instance.
        window (int): Max context window size.
        subsample_t (float): Subsampling threshold.

    Returns:
        list[tuple[int, int]]: List of (centre_id, context_id) pairs.
    """
    ids: list[int] = []
    for tok in tokens:
        wid = vocab.word2id.get(tok)
        if wid is not None:
            if np.random.random() < vocab.subsample_prob(wid, t=subsample_t):
                ids.append(wid)

    pairs: list[tuple[int, int]] = []
    for i, centre in enumerate(ids):
        # dynamic window
        w = np.random.randint(1, window + 1)
        for j in range(max(0, i - w), min(len(ids), i + w + 1)):
            if j != i:
                pairs.append((centre, ids[j]))
    return pairs