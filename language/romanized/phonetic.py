import re


VOWELS = "aeiou"

# Generic Romanized patterns.
# This is intentionally conservative.
PHONETIC_REPLACEMENTS = [
    (re.compile(r"aa+"), "a"),
    (re.compile(r"ee+"), "i"),
    (re.compile(r"ii+"), "i"),
    (re.compile(r"oo+"), "u"),
    (re.compile(r"uu+"), "u"),
]


def normalize_phonetic(word: str) -> str:
    """
    Apply conservative phonetic normalization to a Romanized word.

    This function is language-agnostic and intentionally does
    not decide what a word means.
    """
    result = word.lower()

    for pattern, replacement in PHONETIC_REPLACEMENTS:
        result = pattern.sub(
            replacement,
            result,
        )

    return result