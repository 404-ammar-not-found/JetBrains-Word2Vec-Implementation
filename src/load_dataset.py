from pathlib import Path
import re
import nltk
from nltk.corpus import brown

def load_corpus(filepath: str | None = None) -> list[str]:
    """This loads the corpus if `filepath` is given, otherwise it defaults to the Brown corpus from NLTK. It also lowercases and removes non-letter characters.

    Args:
        filepath (str | None): Path to a text dataset file.

    Returns:
        list[str]: Tokenized words with non-letter characters removed.
    """
    if filepath is None:
        nltk.download("brown")
        tokens = [w.lower() for w in brown.words()]  # ~1M tokens
        return tokens

    text = Path(filepath).read_text(encoding="utf-8", errors="ignore")

    # keep only letters and spaces
    text = re.sub(r"[^a-z\s]", " ", text.lower())
    return text.split()