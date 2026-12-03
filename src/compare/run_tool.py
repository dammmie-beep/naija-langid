"""
Run an existing language-ID tool over the evaluation sets and save its predictions.

    python -m src.compare.run_tool glotlid
    python -m src.compare.run_tool nllb
    python -m src.compare.run_tool openlid
    python -m src.compare.run_tool afrolid      # needs torch + transformers
    python -m src.compare.run_tool naija-langid # this project's model

Each tool sees the same input: the sentence with URLs, @mentions and newlines
removed (case and diacritics untouched). Removing URLs and mentions helps the
other tools too, so the comparison doesn't favour this project's model.

Two predictions are saved per sentence:
    open    the tool's top label over everything it knows, mapped to
            eng/hau/ibo/pcm/yor, or "other" (what you get out of the box)
    closed  the most probable of eng/hau/ibo/pcm/yor among the labels the
            tool supports (what you get if you restrict it to these five)

Writes data/predictions/{tool}_{eval_set}.csv (git-ignored).
"""

import argparse
import re
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
PRED_DIR = ROOT / "data" / "predictions"

LANGS = ["eng", "hau", "ibo", "pcm", "yor"]
EVAL_SETS = {"test": "sentences_test.csv", "stress_test": "sentences_naijasenti_stress_test.csv"}

FASTTEXT_MODELS = {
    "glotlid": ("cis-lmu/glotlid", "model.bin"),
    "nllb": ("facebook/fasttext-language-identification", "model.bin"),
    "openlid": ("laurievb/OpenLID", "model.bin"),
}
AFROLID_MODEL = "UBC-NLP/afrolid_1.5"

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MENTION_RE = re.compile(r"@\w+")
_SPACE_RE = re.compile(r"\s+")


def prepare(text: str) -> str:
    text = _URL_RE.sub(" ", str(text))
    text = _MENTION_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()


def to_ours(label: str) -> str | None:
    """'__label__hau_Latn' / 'hau_Latn' / 'hau' -> 'hau'; other scripts or languages -> None."""
    label = label.replace("__label__", "")
    code, _, script = label.partition("_")
    if code in LANGS and script in ("", "Latn"):
        return code
    return None


def pick(scores: list[tuple[str, float]]) -> tuple[str, str]:
    """From (label, prob) pairs sorted by prob, return (open, closed) predictions."""
    if not scores:
        return "other", "other"
    top = to_ours(scores[0][0]) or "other"
    closed = next((to_ours(lab) for lab, _ in scores if to_ours(lab)), "other")
    return top, closed


def run_fasttext(name: str, texts: list[str]) -> list[tuple[str, str]]:
    import fasttext
    from huggingface_hub import hf_hub_download

    model = fasttext.load_model(hf_hub_download(*FASTTEXT_MODELS[name]))
    out = []
    for t in texts:
        # model.f.predict avoids fastText's NumPy 2 incompatibility in model.predict.
        pairs = model.f.predict(t, -1, 0.0, "strict")
        out.append(pick([(lab, p) for p, lab in pairs]))
    return out


def run_afrolid(texts: list[str], batch_size: int = 64) -> list[tuple[str, str]]:
    import torch
    from transformers import pipeline

    torch.set_num_threads(max(1, torch.get_num_threads()))
    clf = pipeline("text-classification", model=AFROLID_MODEL, top_k=None, device=-1)
    out = []
    start = time.time()
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        for res in clf(batch, truncation=True, max_length=128, batch_size=batch_size):
            out.append(pick([(r["label"], r["score"]) for r in res]))
        if (i // batch_size) % 50 == 0:
            print(f"    {i + len(batch):,}/{len(texts):,}  ({time.time() - start:.0f}s)", flush=True)
    return out


def run_ours(texts: list[str]) -> list[tuple[str, str]]:
    from src.model.predict import load_model

    preds = load_model().predict(texts)
    return [(p, p) for p in preds]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tool", choices=[*FASTTEXT_MODELS, "afrolid", "naija-langid"])
    args = parser.parse_args()

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    for eval_set, filename in EVAL_SETS.items():
        df = pd.read_csv(DATA_DIR / filename, usecols=["text", "lang"]).dropna(subset=["text"])
        df["prepared"] = df["text"].map(prepare)
        empty = df["prepared"] == ""
        if empty.any():
            # e.g. tweets made only of @mentions and links: nothing to identify.
            print(f"  leaving out {int(empty.sum())} sentences that are empty after removing URLs/@mentions")
        df = df[~empty]
        texts = df["prepared"].tolist()
        print(f"{args.tool} on {eval_set} ({len(texts):,} sentences)...", flush=True)
        start = time.time()
        if args.tool in FASTTEXT_MODELS:
            preds = run_fasttext(args.tool, texts)
        elif args.tool == "afrolid":
            preds = run_afrolid(texts)
        else:
            preds = run_ours(texts)
        out = pd.DataFrame(preds, columns=["open", "closed"])
        out.insert(0, "gold", df["lang"].values)
        out.to_csv(PRED_DIR / f"{args.tool}_{eval_set}.csv", index=False)
        print(f"  done in {time.time() - start:.0f}s -> data/predictions/{args.tool}_{eval_set}.csv")


if __name__ == "__main__":
    main()
