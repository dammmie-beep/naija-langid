import pandas as pd

from src.compare.report import score
from src.compare.run_tool import pick, prepare, to_ours


def test_to_ours_maps_codes_and_rejects_other_scripts_and_languages():
    assert to_ours("__label__hau_Latn") == "hau"
    assert to_ours("pcm_Latn") == "pcm"
    assert to_ours("yor") == "yor"
    assert to_ours("__label__eng_Dsrt") is None
    assert to_ours("__label__swh_Latn") is None


def test_pick_returns_open_and_closed_predictions():
    scores = [("__label__swh_Latn", 0.6), ("__label__ibo_Latn", 0.3), ("__label__eng_Latn", 0.1)]
    assert pick(scores) == ("other", "ibo")
    assert pick([("__label__yor_Latn", 0.9), ("__label__eng_Latn", 0.1)]) == ("yor", "yor")
    assert pick([]) == ("other", "other")


def test_prepare_removes_urls_mentions_and_newlines_but_keeps_case():
    assert prepare("@user Ẹ kú\nàárọ̀ https://t.co/x") == "Ẹ kú àárọ̀"


def test_score_handles_unsupported_languages():
    df = pd.DataFrame({
        "gold": ["eng", "eng", "pcm", "pcm"],
        "open": ["other", "eng", "pcm", "eng"],
    })
    s = score(df, "open", supported=["pcm"])
    assert s["accuracy"] == 0.5
    assert s["accuracy_supported"] == 0.5    # only the two pcm rows count
    assert s["other_rate"] == 0.25
    assert s["pcm_as_eng"] is None           # tool can't output English
    assert s["f1"] == {"pcm": 2 / 3}         # eng rows excluded from F1


def test_score_f1_ignores_rows_of_unsupported_gold_languages():
    # A tool with no English puts every English sentence into "ibo".
    df = pd.DataFrame({
        "gold": ["eng", "eng", "eng", "ibo", "ibo"],
        "closed": ["ibo", "ibo", "ibo", "ibo", "ibo"],
    })
    s = score(df, "closed", supported=["ibo"])
    assert s["f1"]["ibo"] == 1.0
    assert s["accuracy"] == 0.4
    assert s["accuracy_supported"] == 1.0
