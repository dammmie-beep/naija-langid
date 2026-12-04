---
license: cc-by-nc-4.0
language:
  - en
  - ha
  - ig
  - yo
  - pcm
library_name: sklearn
pipeline_tag: text-classification
tags:
  - language-identification
  - nigerian-pidgin
  - african-languages
datasets:
  - masakhane/masakhanews
metrics:
  - accuracy
  - f1
model-index:
  - name: naija-langid
    results:
      - task:
          type: text-classification
          name: Language identification
        dataset:
          type: masakhane/masakhanews
          name: MasakhaNEWS (sentence-level, re-split test set)
        metrics:
          - type: accuracy
            value: 0.9938
          - type: f1
            name: macro-F1
            value: 0.9923
      - task:
          type: text-classification
          name: Language identification
        dataset:
          type: naijasenti
          name: NaijaSenti tweets (out-of-domain stress test)
        metrics:
          - type: accuracy
            value: 0.8976
          - type: f1
            name: macro-F1
            value: 0.9130
---

# naija-langid

Sentence-level language identification for **Nigerian Pidgin, Hausa, Igbo,
Yorùbá and English**.

General-purpose language identifiers often mistake Nigerian Pidgin for English.
On Pidgin news sentences, GlotLID does this 46% of the time and Meta's NLLB LID
60% of the time; this model does it 2.7% of the time. It also handles Igbo and
Yorùbá typed without diacritics, which is common on social media.

- **Model:** character n-gram TF-IDF (1–4 characters, word-boundary aware) + logistic regression (scikit-learn)
- **Size:** about 8 MB; predicts thousands of sentences per second on a CPU
- **Labels:** `eng`, `hau`, `ibo`, `pcm`, `yor`
- **Demo (runs in your browser):** https://huggingface.co/spaces/damilola2104/naija-langid-demo
- **Code, data pipeline and full evaluation:** https://github.com/dammmie-beep/naija-langid

## Results

| Evaluation set | Sentences | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| MasakhaNEWS test (news) | 24,838 | 99.4% | 0.992 |
| MasakhaNEWS test, diacritics removed | 24,838 | 99.4% | 0.992 |
| NaijaSenti stress test (tweets, never seen in training) | 71,813 | 89.8% | 0.913 |

F1 by language:

| | eng | hau | ibo | pcm | yor |
|---|---:|---:|---:|---:|---:|
| News | 0.994 | 0.997 | 0.999 | 0.974 | 0.997 |
| Tweets | — | 0.972 | 0.911 | 0.826 | 0.943 |

NaijaSenti has no English, so there is no English score on tweets.

### Compared with existing tools

Same sentences for every tool, with URLs and @mentions removed for all of
them. "Restricted" takes each tool's most probable label among these five languages.

| Tool | News (restricted) | Tweets (out of the box) | Tweets (restricted) | Pidgin → English, news / tweets |
|---|---:|---:|---:|---:|
| **naija-langid** | **99.4%** | **89.8%** | **89.8%** | **2.7% / 14.3%** |
| GlotLID v3 | 95.3% | 79.0% | 87.2% | 45.9% / 25.4% |
| NLLB LID (Meta) | 93.9% | 78.1% | 89.2% | 59.8% / 30.2% |
| AfroLID v1.5 | 46.7% (no English) | 80.4% | 88.6% | — |
| OpenLID | 90.0% (no Pidgin) | 75.4% | 82.4% | — |

The main gain is on Nigerian Pidgin. On Hausa, Igbo and Yorùbá tweets, the
best existing tools are about as good. The news test comes from the same
sources as the training data, so the tweet results are the fairer comparison.
See [`results/tool_comparison.md`](https://github.com/dammmie-beep/naija-langid/blob/main/results/tool_comparison.md).

## How to use

The model is a pickled scikit-learn pipeline. It needs **scikit-learn 1.9.1**,
and the `src/model/pipeline.py` file from this repository must be importable,
because the pipeline refers to its text-cleaning function.

> Loading a pickle runs code from the file. Only load model files from sources you trust.

```python
from huggingface_hub import snapshot_download
import joblib, sys

path = snapshot_download("damilola2104/naija-langid")
sys.path.insert(0, path)                                     # makes src.model.pipeline importable
model = joblib.load(f"{path}/baseline.joblib")

texts = ["How you dey? Wetin you chop today?", "Kedu ka i mere?", "E ku aaro, se daadaa ni?"]
print(model.predict(texts))            # ['pcm' 'ibo' 'yor']
print(model.predict_proba(texts))      # columns in model.classes_ order
```

Install the dependencies with `pip install -r requirements.txt` (included in this repository).

## Training data

- **[MasakhaNEWS](https://huggingface.co/datasets/masakhane/masakhanews)** (CC BY-NC 4.0): news articles in
  English, Hausa, Igbo, Nigerian Pidgin and Yorùbá. The articles are pooled,
  deduplicated, re-split 80/10/10 by language, then split into sentences. No
  sentence appears in more than one split. 202,692 training sentences.
- **Diacritic augmentation:** 99% of Igbo and Yorùbá training sentences have
  tone marks or dots below, but social-media text often doesn't. Each such
  sentence is therefore added again with its diacritics removed, giving 250,469
  training sentences. This raised tweet accuracy from 85.2% to 89.8%.
- Text is lowercased and NFC-normalised, and URLs and @mentions are removed before feature extraction.

**[NaijaSenti](https://github.com/hausanlp/NaijaSenti)** (CC BY 4.0) tweets are
used **only for evaluation**, never for training.

## Limitations

- Only five languages. Text in any other language still gets one of these five labels.
- Sentence-level. Single words and very short phrases are often ambiguous.
- Pidgin vs. English is the hardest pair: 14% of Pidgin tweets are labelled English.
- Trained on news only. Informal, slang-heavy or heavily code-mixed text is less reliable.
- NaijaSenti labels a tweet by the language it was collected for, and some
  tweets are really in English or Pidgin, so the tweet scores are a lower bound.

## Licence

**CC BY-NC 4.0 (non-commercial).** The training data (MasakhaNEWS) is
licensed for non-commercial use, so this model is too. The code on GitHub is MIT-licensed.

## Citation

If you use this model, please cite the datasets it is built on:

```bibtex
@inproceedings{adelani-etal-2023-masakhanews,
  title     = {{MasakhaNEWS}: News Topic Classification for African languages},
  author    = {Adelani, David Ifeoluwa and others},
  booktitle = {Proceedings of IJCNLP-AACL 2023},
  year      = {2023}
}

@inproceedings{muhammad-etal-2022-naijasenti,
  title     = {{NaijaSenti}: A {N}igerian {T}witter Sentiment Corpus for Multilingual Sentiment Analysis},
  author    = {Muhammad, Shamsuddeen Hassan and others},
  booktitle = {Proceedings of the Thirteenth Language Resources and Evaluation Conference},
  year      = {2022}
}
```
