import collections
import numpy as np


class Vocabulary:
    """Vocabulary class that builds a mapping from words to integer ids, keeps track of word frequencies, and provides methods for negative sampling and subsampling.

    Args:
        tokens (list[str]): Token sequence used to build the vocabulary.
        min_freq (int): Minimum frequency to keep a token.

    Returns:
        None
    """

    def __init__(self, tokens: list[str], min_freq: int = 2):
        counts = collections.Counter(tokens)
        # keep words that appear at least min_freq times
        self.word2id: dict[str, int] = {}
        self.id2word: list[str] = []
        self.counts: list[int] = []

        for word, cnt in sorted(counts.items(), key=lambda x: -x[1]):
            if cnt >= min_freq:
                self.word2id[word] = len(self.id2word)
                self.id2word.append(word)
                self.counts.append(cnt)

        self.size = len(self.id2word)
        self.total = sum(self.counts)
        self._build_noise_table()

    def _build_noise_table(self, table_size: int = 100_000):
        """Build a precomputed noise table for efficient negative sampling.

        Args:
            table_size (int): Size of precomputed noise table.

        Returns:
            None
        """
        freqs = np.array(self.counts, dtype=np.float64)
        powered = freqs ** 0.75
        probs = powered / powered.sum()
        self._noise_table = np.random.choice(
            self.size, size=table_size, replace=True, p=probs
        )
        self._table_size = table_size
        self._table_ptr = 0

    def sample_negatives(self, k: int, exclude: set[int]) -> np.ndarray:
        """Sample negative ids for a given set of positive ids.

        Args:
            k (int): Number of negatives to sample.
            exclude (set[int]): IDs to avoid.

        Returns:
            np.ndarray: Array of negative ids.
        """
        negs = []
        while len(negs) < k:
            if self._table_ptr + k > self._table_size:
                self._table_ptr = 0
            candidates = self._noise_table[self._table_ptr: self._table_ptr + k * 2]
            self._table_ptr += k * 2
            for c in candidates:
                if c not in exclude and len(negs) < k:
                    negs.append(c)
        return np.array(negs[:k], dtype=np.int32)

    def sample_negatives_batch(
        self,
        batch_size: int,
        k: int,
        centre_ids: np.ndarray,
        pos_ids: np.ndarray,
    ) -> np.ndarray:
        """Sample negative ids for a batch of centre and context ids.

        Args:
            batch_size (int): Batch size (rows).
            k (int): Negatives per row.
            centre_ids (np.ndarray): Centre ids array.
            pos_ids (np.ndarray): Positive context ids array.

        Returns:
            np.ndarray: Shape (batch_size, k) negative ids.
        """
        negs = np.empty((batch_size, k), dtype=np.int32)
        for i in range(batch_size):
            exclude = {int(centre_ids[i]), int(pos_ids[i])}
            negs[i] = self.sample_negatives(k, exclude)
        return negs

    def subsample_prob(self, word_id: int, t: float = 1e-4) -> float:
        """Compute the probability of keeping a word based on its frequency.

        Args:
            word_id (int): Word id to compute keep probability for.
            t (float): Subsample threshold.

        Returns:
            float: Probability to keep the token.
        """
        if self.total == 0:
            return 0.0

        freq = self.counts[word_id] / self.total
        keep_prob = (np.sqrt(freq / t) + 1) * (t / freq)
        return float(min(1.0, keep_prob))
