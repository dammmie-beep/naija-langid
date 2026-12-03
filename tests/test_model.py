import unicodedata

import pandas as pd

from src.model.pipeline import build_pipeline, clean_text
from src.model.train import evaluate


def test_clean_text_strips_urls_and_mentions_and_lowercases():
    assert clean_text("@user Wetin   DEY happen https://t.co/abc") == "wetin dey happen"


def test_clean_text_keeps_tone_marks_and_applies_nfc():
    decomposed = unicodedata.normalize("NFD", "Ẹ kú àárọ̀")
    expected = unicodedata.normalize("NFC", "ẹ kú àárọ̀")
    assert clean_text(decomposed) == expected


def _toy_data():
    samples = {
        "eng": ["the government said on monday", "people are waiting for the results",
                "the president will travel next week"],
        "pcm": ["wetin dey happen for dis country", "dem no go gree for am",
                "na im be di tin wey dey worry us"],
        "yor": ["ìjọba ti sọ pé àwọn yóò ṣe é", "àwọn ènìyàn ń retí èsì náà",
                "ààrẹ yóò rìnrìn àjò lọ́sẹ̀ tó ń bọ̀"],
    }
    return pd.DataFrame([{"text": t, "lang": lang} for lang, ts in samples.items() for t in ts])


def test_pipeline_fits_and_predicts_known_labels():
    df = _toy_data()
    model = build_pipeline(C=10.0).set_params(tfidf__min_df=1).fit(df["text"], df["lang"])
    assert set(model.predict(df["text"])) <= {"eng", "pcm", "yor"}
    assert (model.predict(df["text"]) == df["lang"]).mean() == 1.0


def test_evaluate_counts_predictions_outside_gold_labels():
    df = _toy_data()
    model = build_pipeline(C=10.0).set_params(tfidf__min_df=1).fit(df["text"], df["lang"])
    no_english = df[df["lang"] != "eng"]
    res = evaluate(model, no_english)
    assert set(res["per_language"]) == {"pcm", "yor"}
    assert "eng" in res["confusion_matrix"]["labels"]
    assert res["n"] == len(no_english)


def test_strip_diacritics_removes_marks_but_keeps_hausa_letters():
    from src.model.pipeline import strip_diacritics
    assert strip_diacritics("Ẹ kú àárọ̀, ṣé dáadáa ni?") == "E ku aaro, se daadaa ni?"
    assert strip_diacritics("Kedu ka ị mere?") == "Kedu ka i mere?"
    assert strip_diacritics("Ƙasar ɗan ɓarna") == "Ƙasar ɗan ɓarna"


def test_add_stripped_copies_only_adds_changed_sentences():
    from src.model.pipeline import add_stripped_copies
    df = pd.DataFrame({"text": ["Ẹ kú àárọ̀", "no accents here"], "lang": ["yor", "eng"]})
    out = add_stripped_copies(df)
    assert out["text"].tolist() == ["Ẹ kú àárọ̀", "no accents here", "E ku aaro"]
    assert out["lang"].tolist() == ["yor", "eng", "yor"]


def test_strip_variant_gives_same_prediction_with_or_without_diacritics():
    df = _toy_data()
    model = build_pipeline(C=10.0, strip_all_diacritics=True).set_params(tfidf__min_df=1)
    model.fit(df["text"], df["lang"])
    with_marks = "àwọn ènìyàn ń retí"
    without = "awon eniyan n reti"
    assert (model.predict_proba([with_marks]) == model.predict_proba([without])).all()
