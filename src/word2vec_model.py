import numpy as np
from vocab import Vocabulary

try:
    import cupy as cp

    CUPY_AVAILABLE = True
except ImportError:
    cp = None
    CUPY_AVAILABLE = False


def _sigmoid(xp, x):
    """Backend-agnostic sigmoid."""
    x = xp.clip(x, -20, 20)
    return 1.0 / (1.0 + xp.exp(-x))


def _to_numpy(x):
    if CUPY_AVAILABLE and isinstance(x, cp.ndarray):
        return cp.asnumpy(x)
    return np.asarray(x)


class Word2VecModel:
    """Explaination here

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
        """Explaination here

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

        sig_pos = _sigmoid(xp, s_pos)
        sig_neg = _sigmoid(xp, s_neg)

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
        return float(_to_numpy(loss)), cache

    def backward(self, cache: dict) -> dict:
        """Explaination here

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
        """Explaination here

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
        """Explaination here

        Args:
            word (str): Token to lookup.
            vocab (Vocabulary): Vocabulary instance.

        Returns:
            np.ndarray | None: Centre embedding or None if OOV.
        """
        wid = vocab.word2id.get(word)
        if wid is None:
            return None
        return _to_numpy(self.W[wid])

    def get_embeddings_numpy(self) -> np.ndarray:
        """Explaination here

        Returns:
            np.ndarray: Centre embeddings on CPU.
        """
        return _to_numpy(self.W)

    def most_similar(
        self,
        word: str,
        vocab: Vocabulary,
        topn: int = 10,
    ) -> list[tuple[str, float]]:
        """Explaination here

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
