"""Check that huggingface/web/langid.js matches the Python pipeline.

Needs Node.js; skipped if it isn't installed. The text-processing tests need
no model. The full-model test needs models/baseline.joblib and runs the export.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from src.model.pipeline import build_pipeline, clean_text

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "huggingface" / "web"
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js not installed")

TRICKY = [
    "How you dey? Wetin you chop today?",
    "  Ẹ kú àárọ̀,\tṣé dáadáa ni?  ",
    "Ẹ kú aàrọ̀",               # decomposed (NFD) Yorùbá
    "@user_1 @Ọlá Kedu ka ị mere? https://t.co/abc www.example.com/x",
    "Ƙasar ɗan ɓarna da wasu　abubuwa",          # Hausa letters, unusual spaces
    "İSTANBUL ΣΟΦΟΣ straße",                                 # casing edge cases
    "a b c",                                                 # words shorter than n
    "emoji 😂😂 dey here 🗣",                                 # astral code points
    "",
]


def run_node(script: str) -> str:
    return subprocess.run([NODE, "--input-type=module", "-e", script], cwd=WEB,
                          capture_output=True, text=True, check=True).stdout


def test_clean_text_and_ngrams_match_python():
    analyzer = build_pipeline().named_steps["tfidf"].build_analyzer()
    script = f"""
        import {{ cleanText, charWbNgrams }} from "./langid.js";
        const texts = {json.dumps(TRICKY)};
        console.log(JSON.stringify(texts.map(t => [cleanText(t), charWbNgrams(cleanText(t), 1, 4)])));
    """
    js = json.loads(run_node(script))
    for text, (js_clean, js_grams) in zip(TRICKY, js):
        assert js_clean == clean_text(text), text
        assert js_grams == analyzer(text), text


@pytest.mark.skipif(not (ROOT / "models" / "baseline.joblib").exists(), reason="no trained model")
def test_probabilities_match_python_model():
    subprocess.run([sys.executable, "-m", "src.model.export_web"], cwd=ROOT, check=True, capture_output=True)
    from src.model.predict import load_model

    model = load_model()
    texts = [t for t in TRICKY if t.strip()] + [
        "Dem no go gree for am, na im make wahala start.",
        "Kedu ka i mere?",
        "E ku aaro, se daadaa ni?",
        "The weather is nice today.",
    ]
    script = f"""
        import fs from "node:fs";
        import {{ LangId }} from "./langid.js";
        const bin = fs.readFileSync("model.bin");
        const m = new LangId(JSON.parse(fs.readFileSync("meta.json")), JSON.parse(fs.readFileSync("vocab.json")),
                             bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
        console.log(JSON.stringify({json.dumps(texts)}.map(t => m.predictProba(t))));
    """
    js = json.loads(run_node(script))
    py = model.predict_proba(texts)
    for text, p_js, p_py in zip(texts, js, py):
        assert max(abs(a - b) for a, b in zip(p_js, p_py)) < 1e-5, text
