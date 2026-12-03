# naija-langid

Sentence-level language identification for Nigerian languages: **Hausa, Igbo, Yorùbá, Nigerian Pidgin and English**.

General-purpose language identifiers often mislabel these languages, especially Nigerian Pidgin, which shares much of its vocabulary with English. This project builds a carefully cleaned, leakage-free dataset and a classifier aimed at telling them apart, on news text and on informal social-media text.

> **Status:** the data pipeline is complete. Model training and evaluation are in progress.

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

## Project structure

```
naija-langid/
├── src/data/
│   ├── download.py     # download + article-level dedup + 80/10/10 split
│   └── process.py      # sentence splitting, length filter, cross-split dedup
├── notebooks/
├── tests/
├── DATA_CARD.md        # dataset documentation
├── DECISIONS.md        # log of data decisions and rationale
└── requirements.txt
```

## Roadmap

- [x] Data download, cleaning and leakage-free splits
- [ ] Baseline model (character n-gram TF-IDF + logistic regression)
- [ ] Per-language evaluation and confusion matrix, including the NaijaSenti stress test
- [ ] Comparison with existing language-ID tools (fastText, GlotLID, AfroLID)
- [ ] Simple Python API and a hosted demo

## Acknowledgements

This project builds on the work of the [Masakhane](https://www.masakhane.io/) community (MasakhaNEWS) and [HausaNLP](https://github.com/hausanlp) (NaijaSenti). If you use the data produced here, please cite the original datasets.

## License

Code is released under the [MIT License](LICENSE).

The datasets keep their own licences: MasakhaNEWS is [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial), and NaijaSenti is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Since the training data is non-commercial, the processed data and any trained models are for **non-commercial use**. See [`DATA_CARD.md`](DATA_CARD.md).
