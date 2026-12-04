# Publishing to Hugging Face

Two repositories are published from this folder:

| Folder | Hugging Face repo type | Suggested name |
|---|---|---|
| `model/` | Model | `naija-langid` |
| `space/` | Space (Gradio SDK, free CPU) | `naija-langid-demo` |

Both also need the trained model file, `models/baseline.joblib` (about 8 MB),
which is not in git. Create it with `python -m src.model.train` (see
[`REPRODUCING.md`](../REPRODUCING.md)).

The published model was trained with **scikit-learn 1.9.1**, which both
`requirements.txt` files pin. If you retrain with a different version, change
both pins to match: a pickled model must be loaded with the version that saved it.

## Option A: command line

```bash
pip install -U "huggingface_hub>=1.0"     # provides the `hf` command
hf auth login                     # paste a token with write access
hf repos create <your-username>/naija-langid --repo-type model
hf upload <your-username>/naija-langid huggingface/model . --repo-type model
hf upload <your-username>/naija-langid models/baseline.joblib baseline.joblib --repo-type model
hf repos create <your-username>/naija-langid-demo --repo-type space --space-sdk gradio
hf upload <your-username>/naija-langid-demo huggingface/space . --repo-type space
hf upload <your-username>/naija-langid-demo models/baseline.joblib baseline.joblib --repo-type space
```

## Option B: web browser

1. On huggingface.co: **New → Model**, named `naija-langid`, licence `cc-by-nc-4.0`.
   Then **Files → Add file → Upload files**, and drag in everything inside
   `huggingface/model/` (keeping the `src/` folder) plus `models/baseline.joblib`.
2. **New → Space**, named `naija-langid-demo`, SDK **Gradio**, hardware **CPU basic**.
   Upload everything inside `huggingface/space/` (keeping the `src/` folder) plus
   `models/baseline.joblib`. The Space builds in a couple of minutes.

## After publishing

- Replace `<your-username>` in `model/README.md` with your Hugging Face username.
- Add the Space and model links to the main README.

If you change `src/model/pipeline.py`, copy it into both `huggingface/*/src/model/`
folders. `tests/test_hf_release.py` fails until you do.
