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
    assert s["pcm_as_eng"] == 0.5
