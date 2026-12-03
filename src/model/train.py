"""
Train and evaluate the baseline language identifier.

Run from the repository root, after src/data/download.py and src/data/process.py:

    python -m src.model.train

1. Applies the diacritics handling in DIACRITICS (see src/model/compare_diacritics.py).
2. Picks C and class weighting on the validation set: mean macro-F1 over the
   original and diacritic-stripped validation sets.
3. Trains the chosen model on the training set.
4. Evaluates it on the in-domain test set (as-is and diacritic-stripped) and
   the NaijaSenti stress test.

Writes:
    models/baseline.joblib   trained pipeline (git-ignored)
    results/metrics.json     all metrics, machine-readable
    results/REPORT.md        per-language tables and confusion matrices
"""

import json
import time
from itertools import product
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.model.pipeline import LABELS, add_stripped_copies, build_pipeline, strip_diacritics

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
MODEL_PATH = ROOT / "models" / "baseline.joblib"
RESULTS_DIR = ROOT / "results"

GRID = {"C": [1.0, 10.0], "class_weight": [None, "balanced"]}

# How diacritics are handled: "keep", "augment" or "strip".
# Chosen by src/model/compare_diacritics.py; see results/diacritics_comparison.md.
DIACRITICS = "augment"


def load(name: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / f"sentences_{name}.csv", usecols=["text", "lang"])
    return df.dropna(subset=["text"]).reset_index(drop=True)


def evaluate(model, df: pd.DataFrame) -> dict:
    """Metrics for one dataset. Every prediction counts, including predictions
    of a language absent from the gold labels (e.g. English on the stress test)."""
    pred = model.predict(df["text"])
    gold_langs = [lang for lang in LABELS if lang in set(df["lang"])]
    report = classification_report(
        df["lang"], pred, labels=gold_langs, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(df["lang"], pred, labels=LABELS)
    return {
        "n": len(df),
        "accuracy": accuracy_score(df["lang"], pred),
        "macro_f1": f1_score(df["lang"], pred, labels=gold_langs, average="macro", zero_division=0),
        "per_language": {
            lang: {k: report[lang][k] for k in ("precision", "recall", "f1-score", "support")}
            for lang in gold_langs
        },
        "confusion_matrix": {
            "labels": LABELS,
            "rows": {gold: dict(zip(LABELS, map(int, cm[i]))) for i, gold in enumerate(LABELS)
                     if gold in gold_langs},
        },
    }


def strip_df(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(text=df["text"].map(strip_diacritics))


def training_data(train: pd.DataFrame) -> pd.DataFrame:
    return add_stripped_copies(train) if DIACRITICS == "augment" else train


def tune(train: pd.DataFrame, val: pd.DataFrame) -> tuple[dict, list[dict]]:
    print("Tuning on validation set (mean macro-F1 over original and stripped)...")
    val_stripped = strip_df(val)
    trials = []
    for C, cw in product(GRID["C"], GRID["class_weight"]):
        start = time.time()
        model = build_pipeline(C=C, class_weight=cw, strip_all_diacritics=DIACRITICS == "strip")
        model.fit(train["text"], train["lang"])
        score = sum(
            f1_score(df["lang"], model.predict(df["text"]), average="macro") for df in (val, val_stripped)
        ) / 2
        trials.append({"C": C, "class_weight": cw, "val_macro_f1": score})
        print(f"  C={C:<5} class_weight={str(cw):<9} val macro-F1={score:.4f}  ({time.time() - start:.0f}s)")
    best = max(trials, key=lambda t: t["val_macro_f1"])
    return {"C": best["C"], "class_weight": best["class_weight"]}, trials


def table_per_language(res: dict) -> str:
    lines = ["| Language | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|"]
    for lang, m in res["per_language"].items():
        lines.append(f"| {lang} | {m['precision']:.3f} | {m['recall']:.3f} | "
                     f"{m['f1-score']:.3f} | {int(m['support']):,} |")
    return "\n".join(lines)


def table_confusion(res: dict) -> str:
    labels = res["confusion_matrix"]["labels"]
    lines = ["| gold \\ predicted | " + " | ".join(labels) + " |",
             "|---|" + "---:|" * len(labels)]
    for gold, row in res["confusion_matrix"]["rows"].items():
        cells = [f"**{row[p]:,}**" if p == gold else f"{row[p]:,}" for p in labels]
        lines.append(f"| {gold} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(params: dict, trials: list[dict], results: dict) -> None:
    test, test_s, stress = results["test"], results["test_stripped"], results["stress_test"]
    pcm_as_eng = stress["confusion_matrix"]["rows"]["pcm"]["eng"]
    pcm_total = sum(stress["confusion_matrix"]["rows"]["pcm"].values())
    tuning = "\n".join(
        f"| {t['C']} | {t['class_weight']} | {t['val_macro_f1']:.4f} |" for t in trials
    )
    report = f"""# Baseline results

Model: character n-gram TF-IDF (`char_wb`, 1–4) + logistic regression.
Diacritics handling: `{DIACRITICS}` (see [`diacritics_comparison.md`](diacritics_comparison.md)).
Selected on validation (mean macro-F1 over original and diacritic-stripped):
`C={params['C']}`, `class_weight={params['class_weight']}`.

Generated by `python -m src.model.train`.

## Summary

| Evaluation set | Sentences | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| MasakhaNEWS test (in-domain, news) | {test['n']:,} | {test['accuracy']:.4f} | {test['macro_f1']:.4f} |
| MasakhaNEWS test, diacritics stripped | {test_s['n']:,} | {test_s['accuracy']:.4f} | {test_s['macro_f1']:.4f} |
| NaijaSenti stress test (out-of-domain, tweets) | {stress['n']:,} | {stress['accuracy']:.4f} | {stress['macro_f1']:.4f} |

On the stress test, {pcm_as_eng:,} of {pcm_total:,} Pidgin tweets ({pcm_as_eng / pcm_total:.1%}) were predicted as English.

## MasakhaNEWS test set

{table_per_language(test)}

Confusion matrix:

{table_confusion(test)}

## NaijaSenti stress test

NaijaSenti has no English, so the `eng` column counts tweets wrongly labelled as English.

{table_per_language(stress)}

Confusion matrix:

{table_confusion(stress)}

## Hyperparameter search (validation set)

| C | class_weight | Mean macro-F1 |
|---:|---|---:|
{tuning}
"""
    (RESULTS_DIR / "REPORT.md").write_text(report, encoding="utf-8")


def main() -> None:
    train, val, test, stress = (load(n) for n in ["train", "val", "test", "naijasenti_stress_test"])
    print(f"Loaded train={len(train):,} val={len(val):,} test={len(test):,} stress={len(stress):,}")

    print(f"Diacritics handling: {DIACRITICS}")
    fit_data = training_data(train)
    print(f"Training sentences: {len(fit_data):,}")
    params, trials = tune(fit_data, val)
    print(f"\nBest: {params}")

    print("Training final model...")
    model = build_pipeline(**params, strip_all_diacritics=DIACRITICS == "strip")
    model.fit(fit_data["text"], fit_data["lang"])

    eval_sets = [("test", test), ("test_stripped", strip_df(test)), ("stress_test", stress)]
    results = {name: evaluate(model, df) for name, df in eval_sets}
    for name, res in results.items():
        print(f"  {name}: accuracy={res['accuracy']:.4f} macro-F1={res['macro_f1']:.4f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    (RESULTS_DIR / "metrics.json").write_text(
        json.dumps({"diacritics": DIACRITICS, "params": params, "tuning": trials, **results}, indent=2), encoding="utf-8"
    )
    write_report(params, trials, results)
    print(f"\nSaved {MODEL_PATH.relative_to(ROOT)}, results/metrics.json, results/REPORT.md")


if __name__ == "__main__":
    main()
