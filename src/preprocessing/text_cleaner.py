import re
import unicodedata

def normalize_unicode(text : str) -> str:
    """
    Normalize unicode while preserving meaningful
    mathematical and compatiblity characters
    """

    return unicodedata.normalize("NFC",text)

def remove_control_characters(text: str) -> str:
    """
    remove unwanted contol char while preserving tabs and newline characters"""

    return "".join(
        character
        for character in text
        if(
            unicodedata.category(character)!= "Cc"
            or character in "\n\t\r"    
        )
    )


def fix_broken_words(text: str) -> str:
    """
    Repair likely English words broken across lines.

    Example:
        infor-\nmation -> information
    """
    #This expression captures the letters before and after a line-breaking hyphen.
    return re.sub(
        r"([a-zA-Z])-[ \t]*\n[ \t]*([a-z])",
        r"\1\2",
        text
    )


def normalize_whitespace(text: str) -> str:
    """
    Normalize unnecessary whitespace while
    preserving line and paragraph boundaries.
    """

    # Standardize newline representations.
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Replace consecutive spaces and tabs.
    text = re.sub(r"[ \t]+", " ", text)

    # Remove spaces surrounding newline characters.
    text = re.sub(r" *\n *", "\n", text)

    # Preserve paragraph breaks but remove excessive
    # consecutive newline characters.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def clean_text(
    text: str,
    repair_broken_words: bool = False
) -> str:
    """
    Apply the complete text-cleaning pipeline.
    """

    # Standardize Unicode characters.
    text = normalize_unicode(text)

    # Remove unwanted control characters.
    text = remove_control_characters(text)

    # Standardize line endings before dehyphenation.
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Optionally repair words broken across lines.
    if repair_broken_words:
        text = fix_broken_words(text)

    # Normalize whitespace.
    text = normalize_whitespace(text)

    return text

