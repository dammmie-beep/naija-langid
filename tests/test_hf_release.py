"""The Hugging Face model repo and Space each ship a copy of src/model/pipeline.py,
because the pickled model refers to it. These copies must stay identical."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "model" / "pipeline.py"


@pytest.mark.parametrize("target", ["model", "space"])
def test_huggingface_pipeline_copy_matches_source(target):
    copy = ROOT / "huggingface" / target / "src" / "model" / "pipeline.py"
    assert copy.read_bytes() == SOURCE.read_bytes(), (
        f"{copy.relative_to(ROOT)} is out of date. Run: "
        f"cp src/model/pipeline.py {copy.relative_to(ROOT)}"
    )


@pytest.mark.parametrize("target", ["model", "space"])
def test_huggingface_requirements_pin_training_sklearn_version(target):
    import sklearn

    reqs = (ROOT / "huggingface" / target / "requirements.txt").read_text()
    pinned = next(line for line in reqs.splitlines() if line.startswith("scikit-learn=="))
    assert pinned == "scikit-learn==1.9.1", "update this test and both requirements.txt files together"
    # Only meaningful when tests run with the version the published model was trained with.
    if sklearn.__version__ != "1.9.1":
        pytest.skip(f"local scikit-learn is {sklearn.__version__}")
