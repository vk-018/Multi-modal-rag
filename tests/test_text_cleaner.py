
from src.preprocessing.text_cleaner import (
    normalize_unicode,
    remove_control_characters,
    normalize_whitespace,
    fix_broken_words,
    clean_text
)


def test_normalize_unicode():
    """Verify canonical Unicode normalization."""

    assert normalize_unicode("e\u0301") == "é"

    # Preserve meaningful mathematical characters.
    assert normalize_unicode("x²") == "x²"


def test_remove_control_characters():
    """Verify unwanted control character removal."""

    text = "Hello\x00 World\nNext line"

    assert remove_control_characters(text) == (
        "Hello World\nNext line"
    )


def test_normalize_whitespace():
    """Verify whitespace normalization."""

    text = "  Hello   World \n\n\n Next paragraph  "

    assert normalize_whitespace(text) == (
        "Hello World\n\nNext paragraph"
    )


def test_fix_broken_words():
    """Verify optional word reconstruction."""

    assert fix_broken_words(
        "infor-\nmation"
    ) == "information"


def test_clean_text():
    """Verify the complete cleaning pipeline."""

    text = "  Hello\x00   World  "

    assert clean_text(text) == "Hello World"


def test_dehyphenation_disabled():
    """Verify that broken-word repair is optional."""

    text = "state-\nof-the-art"

    assert clean_text(text) == text
