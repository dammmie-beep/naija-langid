"""
Shared text cleaning and model definition for the baseline language identifier.

Both training and prediction import from here, so text is always cleaned
the same way.
"""

import re
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

LABELS = ["eng", "hau", "ibo", "pcm", "yor"]

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MENTION_RE = re.compile(r"@\w+")
_SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """NFC-normalise, lowercase, and strip URLs and @mentions.

    URLs and @mentions carry no language signal. Tweets (the stress test)
    are full of them while news sentences are not, so leaving them in would
    let the model key on the domain rather than the language.
    """
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = _URL_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()


def build_pipeline(C: float = 10.0, class_weight: str | None = "balanced") -> Pipeline:
    """Character n-gram TF-IDF + multinomial logistic regression.

    `char_wb` n-grams (1-4 characters, padded at word edges) capture spelling
    patterns and tone-marked characters such as ẹ, ọ, ṣ (Yorùbá) and ị, ụ
    (Igbo) without needing a tokeniser for each language.
    """
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            analyzer="char_wb",
            ngram_range=(1, 4),
            min_df=2,
            sublinear_tf=True,
            max_features=300_000,
            dtype=np.float32,
        )),
        ("clf", LogisticRegression(
            C=C,
            class_weight=class_weight,
            max_iter=2000,
        )),
    ])
