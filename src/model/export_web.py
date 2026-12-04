"""
Export the trained model for the in-browser demo (huggingface/web/).

    python -m src.model.export_web

Reads models/baseline.joblib and writes:
    huggingface/web/vocab.json   n-grams, in feature-index order
    huggingface/web/model.bin    float32 little-endian: idf[F], coef[C*F] (row-major), intercept[C]
    huggingface/web/meta.json    classes, sizes and vectorizer settings

huggingface/web/langid.js reimplements the pipeline (clean_text, char_wb
n-grams, sublinear TF-IDF, L2 norm, logistic regression, softmax) from these files.
tests/test_web_export.py checks it against the Python model.
"""

import json
from pathlib import Path

import numpy as np

from src.model.predict import load_model

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "huggingface" / "web"

# Settings langid.js implements. Export refuses to run if the model differs.
EXPECTED = {
    "analyzer": "char_wb",
    "ngram_range": (1, 4),
    "sublinear_tf": True,
    "norm": "l2",
    "use_idf": True,
    "strip_accents": None,
}


def main() -> None:
    model = load_model()
    tfidf, clf = model.named_steps["tfidf"], model.named_steps["clf"]

    params = tfidf.get_params()
    for key, value in EXPECTED.items():
        if params[key] != value:
            raise SystemExit(f"langid.js does not implement {key}={params[key]!r} (expected {value!r})")
    if params["preprocessor"].__name__ != "clean_text":
        raise SystemExit(f"langid.js implements clean_text, not {params['preprocessor'].__name__}")

    vocab = sorted(tfidf.vocabulary_, key=tfidf.vocabulary_.get)
    n_features, classes = len(vocab), [str(c) for c in clf.classes_]
    blob = np.concatenate([
        tfidf.idf_.astype("<f4"),
        clf.coef_.astype("<f4").ravel(order="C"),
        clf.intercept_.astype("<f4"),
    ])
    assert blob.size == n_features * (len(classes) + 1) + len(classes)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "model.bin").write_bytes(blob.tobytes())
    (OUT_DIR / "meta.json").write_text(json.dumps({
        "classes": classes,
        "n_features": n_features,
        "ngram_range": list(params["ngram_range"]),
        "layout": "float32 LE: idf[n_features], coef[n_classes*n_features] row-major, intercept[n_classes]",
    }, indent=2), encoding="utf-8")
    size = sum((OUT_DIR / f).stat().st_size for f in ("vocab.json", "model.bin", "meta.json"))
    print(f"Exported {n_features:,} features x {len(classes)} classes to {OUT_DIR.relative_to(ROOT)} "
          f"({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
