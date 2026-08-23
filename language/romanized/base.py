from abc import ABC, abstractmethod


class RomanizedNormalizer(ABC):
    """
    Base interface for Romanized-language normalizers.
    """

    @property
    @abstractmethod
    def language_code(self) -> str:
        """Return the language code handled by this normalizer."""
        raise NotImplementedError

    @abstractmethod
    def normalize(self, text: str) -> str:
        """Normalize Romanized text."""
        raise NotImplementedError