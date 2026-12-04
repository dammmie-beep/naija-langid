# Publishing to Hugging Face

Published at:
- **Model:** https://huggingface.co/damilola2104/naija-langid
- **Demo:** https://huggingface.co/spaces/damilola2104/naija-langid-demo

| Folder | Hugging Face repo | Contents |
|---|---|---|
| `model/` | Model `damilola2104/naija-langid` | model card, pinned `requirements.txt`, `src/model/pipeline.py` (needed to unpickle the model), plus `baseline.joblib` |
| `web/` | Static Space `damilola2104/naija-langid-demo` | `index.html`, `langid.js` (the model reimplemented in JavaScript), plus exported weights |

The demo is a **static** Space: the model runs in the visitor's browser, so it
is free to host. Hugging Face only hosts Gradio and Docker Spaces on its free
CPU tier with a PRO subscription.

## Updating after retraining

```bash
python -m src.model.train          # writes models/baseline.joblib
python -m src.model.export_web     # writes web/model.bin, vocab.json, meta.json
python -m pytest                   # includes the JavaScript-vs-Python check (needs Node.js)
```

Then upload, after `hf auth login` with a token that has write access:

```bash
hf upload damilola2104/naija-langid huggingface/model . --repo-type model
hf upload damilola2104/naija-langid models/baseline.joblib baseline.joblib --repo-type model
hf upload damilola2104/naija-langid-demo huggingface/web . --repo-type space
```

Or use the web page: open the repository → **Files → Add file → Upload files**.

The model and the exported weights are generated, so they aren't in git.

## Things to keep in sync

- **scikit-learn version:** the model was trained with scikit-learn 1.9.1, which
  `model/requirements.txt` pins. A pickled model must be loaded with the version
  that saved it, so update the pin if you retrain with a different version.
- **`pipeline.py`:** if you change `src/model/pipeline.py`, copy it to
  `huggingface/model/src/model/pipeline.py`. `tests/test_hf_release.py` fails until you do.
- **Text cleaning in JavaScript:** if you change `clean_text` or the vectorizer
  settings, update `web/langid.js` to match. `tests/test_web_export.py` compares
  the two, and `export_web.py` refuses to export settings that `langid.js` doesn't implement.
