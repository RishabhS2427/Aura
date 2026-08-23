from language.romanized.registry import RomanizedNormalizerRegistry

_registry = RomanizedNormalizerRegistry()


def normalize_romanized(
    text: str,
    language: str,
) -> str:
    """
    Normalize Romanized text using the
    registered language-specific normalizer.

    Unknown languages are returned unchanged.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    if not isinstance(language, str):
        raise TypeError("language must be a string")

    normalizer = _registry.get(
        language.strip().lower()
    )

    if normalizer is None:
        return text

    return normalizer.normalize(text)