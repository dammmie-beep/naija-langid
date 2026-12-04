# naija-langid

Sentence-level language identification for Nigerian languages: **Hausa, Igbo, Yorùbá, Nigerian Pidgin and English**.

General-purpose language identifiers often mislabel these languages, especially Nigerian Pidgin, which shares much of its vocabulary with English. This project builds a carefully cleaned, leakage-free dataset and a classifier aimed at telling them apart, on news text and on informal social-media text.

**[Try the demo →](https://huggingface.co/spaces/damilola2104/naija-langid-demo)** · [Model on Hugging Face](https://huggingface.co/damilola2104/naija-langid)

> **Status:** data pipeline, model and evaluation complete, including handling of text typed without diacritics and a comparison with four existing language-ID tools. The model and a demo are published on Hugging Face.

## Results

Model: character n-gram TF-IDF + logistic regression, trained on MasakhaNEWS news sentences plus diacritic-stripped copies of them. It has never seen a tweet.

| Evaluation set | Sentences | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| MasakhaNEWS test (in-domain, news) | 24,838 | **99.4%** | 0.992 |
| MasakhaNEWS test, diacritics stripped | 24,838 | **99.4%** | 0.992 |
| NaijaSenti stress test (out-of-domain, tweets) | 71,813 | **89.8%** | 0.913 |

Per-language F1:

| | eng | hau | ibo | pcm | yor |
|---|---:|---:|---:|---:|---:|
| News test | 0.994 | 0.997 | 0.999 | 0.974 | 0.997 |
| Tweet stress test | — | 0.972 | 0.911 | 0.826 | 0.943 |

### Handling missing diacritics

99% of Igbo and Yorùbá training sentences have tone marks or dots below (ị, ụ, ẹ, ọ, ṣ…), but only 27.5% of Igbo and 72% of Yorùbá tweets do. The first baseline relied on them and sent **21% of Igbo tweets to Pidgin**. Training on diacritic-stripped copies as well fixed most of this:

| | Stress-test accuracy | Igbo F1 | Pidgin F1 | Igbo tweets predicted as Pidgin |
|---|---:|---:|---:|---:|
| Baseline (text as-is) | 85.2% | 0.814 | 0.703 | 21.2% |
| **With stripped copies (current)** | **89.8%** | **0.911** | **0.826** | **7.0%** |

Accuracy on news text is unchanged. The option was chosen on the validation set only; see [`results/diacritics_comparison.md`](results/diacritics_comparison.md) for all three options tried, and decision 11 in [`DECISIONS.md`](DECISIONS.md).

### What the results show
- **News is nearly solved,** with or without diacritics. The weakest language is Pidgin (F1 0.974), and most of its errors are confusions with English, as expected.
- **Pidgin vs. English is the main remaining weakness on tweets:** 14% of Pidgin tweets are predicted as English.
- **Some "errors" are label noise.** NaijaSenti labels tweets by the language the tweet was collected for, not the language it's written in. Many tweets labelled Igbo or Yorùbá are actually in English or Pidgin, or are only hashtags and links. So the stress-test scores are a lower bound.

Full tables and confusion matrices: [`results/REPORT.md`](results/REPORT.md).

### Comparison with existing tools

Same sentences for every tool, with URLs and @mentions removed for all of them. "Restricted" means taking the tool's most probable label among our five languages, which is the fairer comparison.

| Tool | News accuracy (restricted) | Tweet accuracy (out of the box) | Tweet accuracy (restricted) | Pidgin F1 on tweets | Pidgin → English, news / tweets |
|---|---:|---:|---:|---:|---:|
| **naija-langid** | **99.4%** | **89.8%** | **89.8%** | **0.826** | **2.7% / 14.3%** |
| [GlotLID v3](https://huggingface.co/cis-lmu/glotlid) | 95.3% | 79.0% | 87.2% | 0.772 | 45.9% / 25.4% |
| [NLLB LID](https://huggingface.co/facebook/fasttext-language-identification) (Meta) | 93.9% | 78.1% | 89.2% | 0.793 | 59.8% / 30.2% |
| [AfroLID v1.5](https://huggingface.co/UBC-NLP/afrolid_1.5) | 46.7%¹ | 80.4% | 88.6% | 0.754 | —¹ |
| [OpenLID](https://huggingface.co/laurievb/OpenLID) | 90.0%² | 75.4% | 82.4% | —² | —² |

¹ AfroLID has no English. ² OpenLID has no Nigerian Pidgin.

- **Pidgin is where existing tools fail.** On news, GlotLID labels 46% of Pidgin sentences as English, and Meta's NLLB LID labels 60%; naija-langid labels 2.7%. Pidgin is also naija-langid's biggest advantage on tweets.
- **Out of the box, other tools often answer with a different language.** 12–17% of tweets get a language outside these five, so naija-langid is 9–14 points more accurate on tweets.
- **On Hausa, Igbo and Yorùbá, existing tools are about as good.** Restricted to our five languages, NLLB LID is within 0.6 points on tweets and slightly better on Igbo and Yorùbá tweets. The news test is in-domain for naija-langid, so the tweet results are the fairer comparison.

Details, caveats and per-language F1: [`results/tool_comparison.md`](results/tool_comparison.md).

## Hugging Face

- **Demo:** https://huggingface.co/spaces/damilola2104/naija-langid-demo. The model runs in your browser, so nothing you type is sent to a server.
- **Model:** https://huggingface.co/damilola2104/naija-langid, with a model card covering results, limitations and how to load it.

The demo runs a JavaScript reimplementation of the model ([`huggingface/web/langid.js`](huggingface/web/langid.js)). On all 96,651 evaluation sentences it predicts the same language as the Python model, with probabilities within 0.000002, and a test checks this. Files and update steps: [`huggingface/UPLOAD.md`](huggingface/UPLOAD.md).

## Languages

| Code | Language |
|------|----------|
| `hau` | Hausa |
| `ibo` | Igbo |
| `yor` | Yorùbá |
| `pcm` | Nigerian Pidgin |
| `eng` | English |

## Data

| Dataset | Role | Domain |
|---------|------|--------|
| [MasakhaNEWS](https://huggingface.co/datasets/masakhane/masakhanews) | Train / validation / test | News articles |
| [NaijaSenti](https://github.com/hausanlp/NaijaSenti) | Out-of-domain **stress test** only (never used for training) | Tweets (no English) |

After cleaning, the sentence-level data contains:

| Split | Sentences |
|-------|----------:|
| Train | 202,692 |
| Validation | 24,556 |
| Test | 24,838 |
| NaijaSenti stress test | 71,813 |

How the data is cleaned:
- Unicode **NFC normalisation**, so tone-marked Yorùbá and Hausa text deduplicates correctly.
- Deduplication at both article and sentence level.
- **Cross-split deduplication**: no sentence appears in more than one of train, validation and test.
- Stress-test sentences that also occur in the training data are removed.
- Fragments (under 20 characters or under 3 words) are filtered out.

See [`DATA_CARD.md`](DATA_CARD.md) for sources, per-language counts and known issues, and [`DECISIONS.md`](DECISIONS.md) for the reasoning behind each cleaning choice.

## Quick start

Requires **Python 3.10+**. Run all commands from the repository root.

To check every number in this README on your own machine, with the expected output at each step, see [`REPRODUCING.md`](REPRODUCING.md).

```bash
git clone https://github.com/dammmie-beep/naija-langid.git
cd naija-langid
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Build the dataset:

```bash
python src/data/download.py   # downloads raw TSVs, builds article-level splits
python src/data/process.py    # sentence-splits, filters and deduplicates
```

Outputs are written to `data/processed/`:

| File | Contents |
|------|----------|
| `sentences_train.csv`, `sentences_val.csv`, `sentences_test.csv` | MasakhaNEWS sentences with `text`, `lang`, `source`, `source_split`, `split` |
| `sentences_naijasenti_stress_test.csv` | NaijaSenti tweet sentences for out-of-domain evaluation |

Train and evaluate the model (about 6 minutes on a 4-core machine):

```bash
python -m src.model.train
```

This saves the model to `models/baseline.joblib` and writes `results/metrics.json` and `results/REPORT.md`.

To reproduce the diacritics comparison (about 4 minutes): `python -m src.model.compare_diacritics`.

To reproduce the tool comparison (AfroLID takes about 45 minutes on CPU; the others take a minute or two):

```bash
pip install fasttext
for tool in naija-langid glotlid nllb openlid; do python -m src.compare.run_tool $tool; done
pip install torch "transformers>=4.40,<5"     # only needed for AfroLID
python -m src.compare.run_tool afrolid
python -m src.compare.report
```

Predict:

```bash
python -m src.model.predict "How you dey? Wetin you chop today?" "Ina kwana, yaya aiki?"
```

```
pcm  0.99  How you dey? Wetin you chop today?
hau  0.99  Ina kwana, yaya aiki?
```

Or from Python:

```python
from src.model.predict import predict
predict("Ẹ kú àárọ̀, ṣé dáadáa ni?")
# [{'text': 'Ẹ kú àárọ̀, ṣé dáadáa ni?', 'lang': 'yor', 'confidence': 0.99...}]
```

Run the tests:

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Project structure

```
naija-langid/
├── src/data/
│   ├── download.py     # download + article-level dedup + 80/10/10 split
│   └── process.py      # sentence splitting, length filter, cross-split dedup
├── src/model/
│   ├── pipeline.py     # text cleaning + TF-IDF / logistic regression definition
│   ├── train.py        # tuning, training, evaluation, report
│   ├── compare_diacritics.py  # keep / augment / strip comparison
│   ├── predict.py      # predict() API and command line
│   └── export_web.py   # export weights for the in-browser demo
├── src/compare/
│   ├── run_tool.py     # run GlotLID / NLLB LID / OpenLID / AfroLID / this model
│   └── report.py       # score all tools → results/tool_comparison.md
├── huggingface/        # model card (model/) and in-browser demo (web/) for Hugging Face
├── results/            # metrics, reports and comparisons
├── notebooks/
├── tests/
├── DATA_CARD.md        # dataset documentation
├── DECISIONS.md        # log of data decisions and rationale
├── REPRODUCING.md      # step-by-step guide to reproduce all results
└── requirements.txt
```

## Roadmap

- [x] Data download, cleaning and leakage-free splits
- [x] Baseline model (character n-gram TF-IDF + logistic regression)
- [x] Per-language evaluation and confusion matrix, including the NaijaSenti stress test
- [x] Simple Python API and command line
- [x] Comparison with existing language-ID tools (GlotLID, NLLB LID, OpenLID, AfroLID)
- [x] Robustness to missing diacritics (train with diacritic-stripped copies)
- [x] Publish the model on Hugging Face with a hosted demo

## Acknowledgements

This project builds on the work of the [Masakhane](https://www.masakhane.io/) community (MasakhaNEWS) and [HausaNLP](https://github.com/hausanlp) (NaijaSenti). If you use the data produced here, please cite the original datasets.

## License

Code is released under the [MIT License](LICENSE).

The datasets keep their own licences: MasakhaNEWS is [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial), and NaijaSenti is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Since the training data is non-commercial, the processed data and any trained models are for **non-commercial use**. See [`DATA_CARD.md`](DATA_CARD.md).
