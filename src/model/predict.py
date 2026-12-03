"""
Predict the language of text with the trained baseline.

From Python (run from the repository root):

    from src.model.predict import predict
    predict(["How you dey?", "Ẹ kú àárọ̀"])
    # [{'text': 'How you dey?', 'lang': 'pcm', 'confidence': 0.9...}, ...]

From the command line:

    python -m src.model.predict "How you dey?" "Ina kwana?"
"""

import sys
from functools import lru_cache
from pathlib import Path

import joblib

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "baseline.joblib"


@lru_cache(maxsize=1)
def load_model(path: Path = MODEL_PATH):
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Train it first: python -m src.model.train")
    return joblib.load(path)


def predict(texts: str | list[str]) -> list[dict]:
    if isinstance(texts, str):
        texts = [texts]
    model = load_model()
    probs = model.predict_proba(texts)
    classes = model.classes_
    return [
        {"text": t, "lang": classes[p.argmax()], "confidence": float(p.max())}
        for t, p in zip(texts, probs)
    ]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('Usage: python -m src.model.predict "some text" ["more text" ...]')
    for r in predict(sys.argv[1:]):
        print(f"{r['lang']}  {r['confidence']:.2f}  {r['text']}")
