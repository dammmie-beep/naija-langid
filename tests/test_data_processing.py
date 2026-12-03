import unicodedata

import pandas as pd

from src.data.process import deduplicate_across, deduplicate_senti, is_long_enough, nfc, split_sentences


def test_split_sentences_on_punctuation_and_newlines():
    text = "Ina kwana? Lafiya lau.\nYaya aiki!  Da kyau"
    assert split_sentences(text) == ["Ina kwana?", "Lafiya lau.", "Yaya aiki!", "Da kyau"]


def test_split_sentences_drops_empty_pieces():
    assert split_sentences("\n\n  Hello there.  \n\n") == ["Hello there."]


def test_length_filter_needs_both_chars_and_words():
    assert is_long_enough("Wetin dey happen for here")
    assert not is_long_enough("Too short")                                   # < 20 chars
    assert not is_long_enough("https://example.com/a-very-long-url-path")    # 1 word
    assert not is_long_enough("Supercalifragilistic expialidocious")         # 2 words


def test_nfc_makes_decomposed_and_composed_yoruba_equal():
    composed = unicodedata.normalize("NFC", "Ẹ kú àárọ̀")
    decomposed = unicodedata.normalize("NFD", "Ẹ kú àárọ̀")
    assert composed != decomposed
    out = nfc(pd.Series([composed, decomposed]))
    assert out[0] == out[1]


def test_cross_split_dedup_keeps_sentence_in_earliest_split():
    def df(texts):
        return pd.DataFrame({"text": texts, "lang": "pcm"})

    result = deduplicate_across({
        "train": df(["a", "b", "b"]),
        "val": df(["b", "c"]),
        "test": df(["a", "c", "d"]),
    })
    assert result["train"]["text"].tolist() == ["a", "b"]
    assert result["val"]["text"].tolist() == ["c"]
    assert result["test"]["text"].tolist() == ["d"]


def test_stress_test_drops_sentences_seen_in_train():
    senti = pd.DataFrame({"text": ["x", "y", "y", "z"], "lang": "hau"})
    out = deduplicate_senti(senti, train_texts={"z"})
    assert out["text"].tolist() == ["x", "y"]
