"""
Score every tool's saved predictions and write the comparison report.

Run after src/compare/run_tool.py has been run for each tool:

    python -m src.compare.report

Writes results/tool_comparison.md and results/tool_comparison.json.
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

from src.compare.run_tool import EVAL_SETS, LANGS, PRED_DIR, ROOT

RESULTS_DIR = ROOT / "results"

# name in tables, prediction-file prefix, languages the tool can output, link
TOOLS = [
    ("naija-langid (this project)", "naija-langid", LANGS, None),
    ("GlotLID v3", "glotlid", LANGS, "https://huggingface.co/cis-lmu/glotlid"),
    ("NLLB LID (Meta)", "nllb", LANGS, "https://huggingface.co/facebook/fasttext-language-identification"),
    ("OpenLID", "openlid", ["eng", "hau", "ibo", "yor"], "https://huggingface.co/laurievb/OpenLID"),
    ("AfroLID v1.5", "afrolid", ["hau", "ibo", "pcm", "yor"], "https://huggingface.co/UBC-NLP/afrolid_1.5"),
]
SET_TITLES = {
    "test": "MasakhaNEWS test (news)",
    "stress_test": "NaijaSenti stress test (tweets)",
}


def score(df: pd.DataFrame, col: str, supported: list[str]) -> dict:
    """Accuracy over all rows, plus accuracy and F1 over rows whose gold language
    the tool supports.

    F1 uses only supported rows because a tool that cannot output a language
    (e.g. AfroLID has no English) must assign those sentences to some other
    label, which would unfairly lower that label's precision.
    """
    gold, pred = df["gold"], df[col]
    present = [lang for lang in LANGS if lang in set(gold)]
    scored = [lang for lang in present if lang in supported]
    on_supported = gold.isin(supported)
    per_lang = f1_score(gold[on_supported], pred[on_supported], labels=scored, average=None, zero_division=0)
    can_say_eng = "eng" in supported and "pcm" in scored
    return {
        "accuracy": float((gold == pred).mean()),
        "accuracy_supported": float((gold[on_supported] == pred[on_supported]).mean()),
        "macro_f1": float(per_lang.mean()),
        "f1": {lang: float(f) for lang, f in zip(scored, per_lang)},
        "recall": {lang: float((pred[gold == lang] == lang).mean()) for lang in present},
        "other_rate": float((pred == "other").mean()),
        "pcm_as_eng": float((pred[gold == "pcm"] == "eng").mean()) if can_say_eng else None,
    }


def fmt(x: float | None, pct: bool = True) -> str:
    if x is None:
        return "—"
    return f"{x:.1%}" if pct else f"{x:.3f}"


def section(eval_set: str, results: dict) -> str:
    rows = [r for r in results if eval_set in r["scores"]]
    present = list(rows[0]["scores"][eval_set]["closed"]["recall"])
    summary = []
    for r in rows:
        o, c = r["scores"][eval_set]["open"], r["scores"][eval_set]["closed"]
        missing = [lang for lang in present if lang not in r["supported"]]
        name = f"**{r['name']}**" if r["key"] == "naija-langid" else r["name"]
        summary.append(
            f"| {name} | {'all' if not missing else 'no ' + ', '.join(missing)} | "
            f"{fmt(o['accuracy'])} | {fmt(o['other_rate'])} | {fmt(c['accuracy'])} | "
            f"{fmt(c['accuracy_supported'])} | {fmt(c['macro_f1'], pct=False)} | {fmt(c['pcm_as_eng'])} |"
        )
    f1_rows = []
    for r in rows:
        c = r["scores"][eval_set]["closed"]
        cells = [fmt(c["f1"][lang], pct=False) if lang in r["supported"] else "n/a" for lang in present]
        name = f"**{r['name']}**" if r["key"] == "naija-langid" else r["name"]
        f1_rows.append(f"| {name} | " + " | ".join(cells) + " |")
    n = rows[0]["n"][eval_set]
    return f"""## {SET_TITLES[eval_set]} ({n:,} sentences)

| Tool | Languages missing | Accuracy (out of the box) | Predicted another language | Accuracy (restricted to our 5) | Restricted, supported languages only | Macro-F1 (restricted) | Pidgin → English |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(summary)}

F1 by language (restricted to our 5; for tools missing a language, computed on the languages they support):

| Tool | {' | '.join(present)} |
|---|{'---:|' * len(present)}
{chr(10).join(f1_rows)}
"""


def main() -> None:
    results = []
    for name, key, supported, link in TOOLS:
        entry = {"name": name, "key": key, "supported": supported, "link": link, "scores": {}, "n": {}}
        for eval_set in EVAL_SETS:
            path = PRED_DIR / f"{key}_{eval_set}.csv"
            if not path.exists():
                print(f"  skipping {key} on {eval_set}: {path.name} not found")
                continue
            df = pd.read_csv(path, keep_default_na=False)
            entry["n"][eval_set] = len(df)
            entry["scores"][eval_set] = {col: score(df, col, supported) for col in ("open", "closed")}
        if entry["scores"]:
            results.append(entry)

    tool_list = "\n".join(
        f"- [{r['name']}]({r['link']})" if r["link"] else f"- {r['name']}: `models/baseline.joblib`"
        for r in results
    )
    report = f"""# Comparison with existing language-ID tools

Generated by `python -m src.compare.run_tool <tool>` for each tool, then
`python -m src.compare.report`.

Tools:
{tool_list}

How to read the tables:
- Every tool gets the same input: the sentence with URLs, @mentions and line
  breaks removed (case and diacritics unchanged). 22 stress-test tweets that
  are only @mentions and links are left out for every tool.
- **Accuracy (out of the box)**: the tool's top prediction over every language
  it knows. If it picks a language outside our five, that counts as wrong
  ("Predicted another language").
- **Accuracy (restricted to our 5)**: the tool's most probable label among
  eng/hau/ibo/pcm/yor. This is the fairer comparison, since this project's model
  only chooses among these five.
- **Restricted, supported languages only**: the same, but leaving out gold
  languages the tool cannot output (AfroLID has no English; OpenLID has no Pidgin).
- **Macro-F1 and F1 by language** use only sentences whose gold language the
  tool supports. Otherwise, a tool without English would be forced to put
  English sentences into some other label, which would unfairly lower that
  label's precision.
- **Pidgin → English** is shown only for tools that can output both languages.
- naija-langid only knows these five languages, so both of its accuracy columns are the same.

Caveats:
- The MasakhaNEWS test set is **in-domain for naija-langid**: same news sources
  as its training data, though no sentence appears in both. The tweet stress
  test is out-of-domain for every tool, so it is the fairer comparison.
- Other tools' training data may overlap with these sets. For example, BBC
  news in Hausa, Igbo, Yorùbá and Pidgin is a common web source.
- NaijaSenti labels are the language a tweet was collected for, and some
  tweets are really in English or Pidgin, so all stress-test scores are lower bounds.

{section("test", results)}
{section("stress_test", results)}"""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "tool_comparison.md").write_text(report, encoding="utf-8")
    (RESULTS_DIR / "tool_comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Wrote results/tool_comparison.md and results/tool_comparison.json")


if __name__ == "__main__":
    main()
