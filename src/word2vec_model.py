import numpy as np
from vocab import Vocabulary
from utility import sigmoid

try:
    import cupy as cp

    CUPY_AVAILABLE = True
except ImportError:
    cp = None
    CUPY_AVAILABLE = False


def to_backend(x):
    """
    Convert array to backend-agnostic format.

    Args:
        x (np.ndarray or cp.ndarray): Input array.
    Returns:
        np.ndarray or cp.ndarray: Array on the appropriate backend.
    """
    if CUPY_AVAILABLE and isinstance(x, cp.ndarray):
        return cp.asnumpy(x)
    return np.asarray(x)


class Word2VecModel:
    """ Word2Vec skip-gram with negative sampling (SGNS) model implementation. Uses separate matrices for centre and context embeddings, and supports GPU acceleration with CuPy if available.

    Args:
        vocab_size (int): Vocabulary size.
        embed_dim (int): Embedding dimensionality.

    Returns:
        None
    """

    def __init__(self, vocab_size: int, embed_dim: int):
        self.V = vocab_size
        self.d = embed_dim

        self.W = (np.random.rand(vocab_size, embed_dim) - 0.5) / embed_dim
        self.W = self.W.astype(np.float32)

        # Initialise context vectors randomly as well (avoid cold-start deadlock)
        C_cpu = (np.random.rand(vocab_size, embed_dim) - 0.5) / embed_dim
        C_cpu = C_cpu.astype(np.float32)

        if CUPY_AVAILABLE:
            # Move embeddings to GPU once.
            self.W = cp.array(self.W)
            self.C = cp.array(C_cpu)
        else:
            self.C = C_cpu

    def forward(
        self,
        centre_ids: np.ndarray,
        pos_ids: np.ndarray,
        neg_ids: np.ndarray,
    ) -> tuple[float, dict]:
        """Perform forward pass through the model.

        Args:
            centre_ids (np.ndarray): Centre word ids (B,).
            pos_ids (np.ndarray): Positive context ids (B,).
            neg_ids (np.ndarray): Negative ids (B, K).

        Returns:
            tuple[float, dict]: Loss and cache for backward.
        """
        xp = cp if CUPY_AVAILABLE else np

        centre_ids = xp.asarray(centre_ids, dtype=xp.int32)
        pos_ids = xp.asarray(pos_ids, dtype=xp.int32)
        neg_ids = xp.asarray(neg_ids, dtype=xp.int32)

        v_c = self.W[centre_ids]   # (B, d)
        u_o = self.C[pos_ids]      # (B, d)
        u_neg = self.C[neg_ids]    # (B, K, d)

        s_pos = xp.einsum("bd,bd->b", v_c, u_o)
        s_neg = xp.einsum("bd,bkd->bk", v_c, u_neg)

        sig_pos = sigmoid(xp, s_pos)
        sig_neg = sigmoid(xp, s_neg)

        loss = -xp.log(sig_pos + 1e-10).mean() - xp.log(1 - sig_neg + 1e-10).mean()

        cache = {
            "v_c": v_c,
            "u_o": u_o,
            "u_neg": u_neg,
            "sig_pos": sig_pos,
            "sig_neg": sig_neg,
            "centre_ids": centre_ids,
            "pos_ids": pos_ids,
            "neg_ids": neg_ids,
            "B": int(centre_ids.shape[0]),
        }
        return float(to_backend(loss)), cache

    def backward(self, cache: dict) -> dict:
        """Perform backward pass through the model.

        Args:
            cache (dict): Cached forward intermediates.

        Returns:
            dict: Gradients for centre, pos, and neg embeddings.
        """
        xp = cp if CUPY_AVAILABLE else np

        v_c = cache["v_c"]
        u_o = cache["u_o"]
        u_neg = cache["u_neg"]
        sig_pos = cache["sig_pos"]
        sig_neg = cache["sig_neg"]
        batch_size = cache["B"]

        # Use sum-semantics for gradients (do not divide by batch size here).
        # The training loop will scale the learning rate by the batch size.
        e_pos = sig_pos - 1.0
        e_neg = sig_neg

        grad_v_c = e_pos[:, None] * u_o + xp.einsum("bk,bkd->bd", e_neg, u_neg)
        grad_u_o = e_pos[:, None] * v_c
        grad_u_neg = xp.einsum("bk,bd->bkd", e_neg, v_c)

        return {
            "grad_v_c": grad_v_c,
            "grad_u_o": grad_u_o,
            "grad_u_neg": grad_u_neg,
        }

    def update(self, cache: dict, grads: dict, lr: float):
        """Update embeddings using computed gradients.

        Args:
            cache (dict): Cached forward intermediates.
            grads (dict): Gradients computed in backward.
            lr (float): Learning rate to apply.

        Returns:
            None
        """
        xp = cp if CUPY_AVAILABLE else np

        centre_ids = cache["centre_ids"]
        pos_ids = cache["pos_ids"]
        neg_ids = cache["neg_ids"]

        xp.add.at(self.W, centre_ids, -lr * grads["grad_v_c"])
        xp.add.at(self.C, pos_ids, -lr * grads["grad_u_o"])
        xp.add.at(
            self.C,
            neg_ids.ravel(),
            -lr * grads["grad_u_neg"].reshape(-1, self.d),
        )

    def get_vector(self, word: str, vocab: Vocabulary) -> np.ndarray | None:
        """Get the embedding for a given word.

        Args:
            word (str): Token to lookup.
            vocab (Vocabulary): Vocabulary instance.

        Returns:
            np.ndarray | None: Centre embedding or None if OOV.
        """
        wid = vocab.word2id.get(word)
        if wid is None:
            return None
        return to_backend(self.W[wid])

    def get_embeddings_numpy(self) -> np.ndarray:
        """Get the centre embeddings on CPU.

        Returns:
            np.ndarray: Centre embeddings on CPU.
        """
        return to_backend(self.W)

    def most_similar(
        self,
        word: str,
        vocab: Vocabulary,
        topn: int = 10,
    ) -> list[tuple[str, float]]:
        """Find the most similar words to a given query word based on cosine similarity.

        Args:
            word (str): Query token.
            vocab (Vocabulary): Vocabulary instance.
            topn (int): Number of neighbours to return.

        Returns:
            list[tuple[str, float]]: Top (word, similarity) pairs.
        """
        vec = self.get_vector(word, vocab)
        if vec is None:
            return []

        w_cpu = self.get_embeddings_numpy()
        norms = np.linalg.norm(w_cpu, axis=1, keepdims=True) + 1e-10
        w_norm = w_cpu / norms
        query_norm = vec / (np.linalg.norm(vec) + 1e-10)

        sims = w_norm @ query_norm
        sims[vocab.word2id[word]] = -2
        top_ids = np.argsort(sims)[::-1][:topn]

        return [(vocab.id2word[i], float(sims[i])) for i in top_ids]
