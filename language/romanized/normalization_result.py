from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class NormalizationResult:
    """
    Result of Romanized-language normalization.
    """

    original_text: str
    normalized_text: str
    language_code: str
    script: str
    was_modified: bool
    confidence: Optional[float] = None