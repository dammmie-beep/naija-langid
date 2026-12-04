"""
Gradio demo for naija-langid: sentence-level language identification for
Hausa, Igbo, Yorùbá, Nigerian Pidgin and English.
"""

from pathlib import Path

import gradio as gr
import joblib

# The pickled pipeline refers to src.model.pipeline.clean_text, so that module
# must be importable; it ships alongside this file in src/model/pipeline.py.
import src.model.pipeline  # noqa: F401

MODEL_PATH = Path(__file__).parent / "baseline.joblib"
MODEL = joblib.load(MODEL_PATH)

NAMES = {
    "eng": "English",
    "hau": "Hausa",
    "ibo": "Igbo",
    "pcm": "Nigerian Pidgin",
    "yor": "Yorùbá",
}

EXAMPLES = [
    "How you dey? Wetin you chop today?",
    "Dem no go gree for am, na im make wahala start.",
    "Ina kwana, yaya aiki?",
    "Kedu ka ị mere?",
    "Kedu ka i mere?",
    "Ẹ kú àárọ̀, ṣé dáadáa ni?",
    "E ku aaro, se daadaa ni?",
    "The weather is nice today.",
]

DESCRIPTION = """
Identifies whether a sentence is **Nigerian Pidgin, Hausa, Igbo, Yorùbá or English**.

Existing language-ID tools often mistake Nigerian Pidgin for English: GlotLID
does this for 46% of Pidgin news sentences and Meta's NLLB LID for 60%. This
model does it for 2.7%. It also handles Igbo and Yorùbá typed without
diacritics, as is common on social media.

Accuracy: **99.4%** on news, **89.8%** on tweets it was never trained on.
[Code, data and evaluation on GitHub](https://github.com/dammmie-beep/naija-langid).
"""

ARTICLE = """
**Limitations**
- It only knows these five languages. Text in any other language still gets one of these five labels.
- It works best on full sentences; a single word is often ambiguous.
- Pidgin vs. English is the hardest pair, especially for short or code-mixed text.
- It was trained on news only (MasakhaNEWS), so very informal or slang-heavy text is less reliable.

**Licence:** CC BY-NC 4.0 (non-commercial), because the training data (MasakhaNEWS) is CC BY-NC 4.0.
"""


def identify(text: str) -> dict[str, float]:
    text = (text or "").strip()
    if not text:
        return {}
    probs = MODEL.predict_proba([text])[0]
    return {NAMES[code]: float(p) for code, p in zip(MODEL.classes_, probs)}


demo = gr.Interface(
    fn=identify,
    inputs=gr.Textbox(label="Sentence", lines=3, placeholder="Type or paste a sentence…"),
    outputs=gr.Label(label="Language", num_top_classes=5),
    examples=EXAMPLES,
    title="naija-langid: Nigerian language identification",
    description=DESCRIPTION,
    article=ARTICLE,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
