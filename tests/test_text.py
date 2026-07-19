import pytest

from emotion_classifier.text import clean_text, tokenize_text, validate_inference_text


def test_cleaning_retains_emotion_punctuation() -> None:
    assert clean_text("  This is GREAT!!!   Why?  ") == "This is GREAT!!! Why?"
    assert tokenize_text("This is GREAT!!! Why?") == [
        "this",
        "is",
        "great",
        "!",
        "!",
        "!",
        "why",
        "?",
    ]


def test_urls_are_normalized() -> None:
    assert clean_text("Look at https://example.com now!") == "Look at <url> now!"


def test_empty_input_is_rejected() -> None:
    with pytest.raises(ValueError, match="Enter some text"):
        validate_inference_text("   ")


def test_overlong_input_is_truncated() -> None:
    value, was_truncated = validate_inference_text("a" * 20, max_characters=10)
    assert value == "a" * 10
    assert was_truncated is True
