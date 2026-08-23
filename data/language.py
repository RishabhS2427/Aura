from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class LanguageDefinition:
    """
    Describes a language supported by AURA.
    """

    name: str
    code: str
    scripts: List[str]