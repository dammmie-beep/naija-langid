# Reproducing the results

This guide reproduces every number in the README on your own machine, from a
fresh clone. Training is deterministic (fixed random seeds, deterministic
TF-IDF and LBFGS), so with the same library versions you should get the same
numbers. Different library versions can shift them by about ±0.1 point.

Run every command from the repository root.

## 1. Set up

Requires Python 3.10 or newer.

```bash
git clone https://github.com/dammmie-beep/naija-langid.git
cd naija-langid
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
```

The published results were produced with these versions. To match them exactly, install them:

```bash
pip install "scikit-learn==1.9.1" "pandas==3.1.2" "numpy==2.5.5" "joblib==1.6.0"
```

Check that the tests pass (about 1 second, no data needed):

```bash
python -m pytest
```

## 2. Build the dataset (about 2 minutes)

```bash
python src/data/download.py
python src/data/process.py
```

`download.py` should print:

| Line | Expected |
|---|---|
| MasakhaNEWS pooled | `13409 rows → 13280 after deduplication` |
| NaijaSenti pooled | `63550 rows → 61135 after deduplication` |

`process.py` should end with this table:

| lang | train | val | test | stress_test |
|---|---:|---:|---:|---:|
| eng | 91,982 | 11,178 | 11,502 | 0 |
| hau | 40,775 | 4,780 | 4,857 | 24,049 |
| ibo | 23,156 | 2,987 | 3,044 | 17,684 |
| pcm | 22,426 | 2,527 | 2,455 | 8,449 |
| yor | 24,353 | 3,084 | 2,980 | 21,631 |
| **TOTAL** | **202,692** | **24,556** | **24,838** | **71,813** |

## 3. Train and evaluate (about 6 minutes on 4 CPU cores)

```bash
python -m src.model.train
```

Expected output:

```
Diacritics handling: augment
Training sentences: 250,469
Tuning on validation set (mean macro-F1 over original and stripped)...
  C=1.0   class_weight=None      val macro-F1=0.9934
  C=1.0   class_weight=balanced  val macro-F1=0.9912
  C=10.0  class_weight=None      val macro-F1=0.9941
  C=10.0  class_weight=balanced  val macro-F1=0.9899

Best: {'C': 10.0, 'class_weight': None}
Training final model...
  test: accuracy=0.9938 macro-F1=0.9923
  test_stripped: accuracy=0.9936 macro-F1=0.9919
  stress_test: accuracy=0.8976 macro-F1=0.9130
```

This also writes `models/baseline.joblib` (about 8 MB) and regenerates
`results/REPORT.md` and `results/metrics.json`. If your numbers match, `git diff results/` should show no changes, or changes only in the last decimal place.

Try a few predictions:

```bash
python -m src.model.predict "How you dey? Wetin you chop today?" "Ina kwana, yaya aiki?" "Kedu ka i mere?" "E ku aaro, se daadaa ni?" "The weather is nice today"
```

Expected labels, in order: `pcm`, `hau`, `ibo`, `yor`, `eng`.

## 4. Diacritics comparison (optional, about 4 minutes)

```bash
python -m src.model.compare_diacritics
```

Expected stress-test accuracy: `keep` 0.8515, `augment` 0.8976, `strip` 0.9071.
`augment` is selected (best on validation). Full table: `results/diacritics_comparison.md`.

## 5. Comparison with other tools (optional)

The fastText-based tools take a minute or two in total. AfroLID is a neural
model and takes about 45 minutes on CPU.

```bash
pip install fasttext
for tool in naija-langid glotlid nllb openlid; do python -m src.compare.run_tool $tool; done
pip install torch "transformers>=4.40,<5"     # only for AfroLID
python -m src.compare.run_tool afrolid
python -m src.compare.report
```

The models download from Hugging Face on first use. fastText's `model.predict`
doesn't work with NumPy 2, so the script calls its lower-level predict instead,
which needs no changes from you.

Expected accuracy (restricted to our five languages):

| Tool | News | Tweets |
|---|---:|---:|
| naija-langid | 99.4% | 89.8% |
| GlotLID v3 | 95.3% | 87.2% |
| NLLB LID | 93.9% | 89.2% |
| AfroLID v1.5 | 46.7% (no English) | 88.6% |
| OpenLID | 90.0% (no Pidgin) | 82.4% |

The tool comparison scores 71,791 tweets rather than 71,813. It leaves out 22
tweets that are only @mentions and links, because they're empty once those are
removed. Full tables: `results/tool_comparison.md`.

## Where each README number comes from

| README number | Command | Where to look |
|---|---|---|
| 99.4% news accuracy | `python -m src.model.train` | `test: accuracy=0.9938` |
| 99.4% news accuracy, diacritics stripped | `python -m src.model.train` | `test_stripped: accuracy=0.9936` |
| 89.8% tweet accuracy | `python -m src.model.train` | `stress_test: accuracy=0.8976` |
| Per-language F1 | `python -m src.model.train` | `results/REPORT.md` |
| 85.2% → 89.8%, Igbo → Pidgin 21.2% → 7.0% | `python -m src.model.compare_diacritics` | `results/diacritics_comparison.md` |
| Tool comparison table | `python -m src.compare.report` | `results/tool_comparison.md` |

## If your numbers differ

- **Different row counts in step 2:** an upstream dataset may have changed. Check the dates of the files in `data/raw/`, and compare with the data card.
- **Small metric differences (≤0.1 point):** usually a different scikit-learn or NumPy version. Install the versions listed in step 1.
- **Larger differences:** please open an issue with your `pip freeze` output and the full log.
