from typing import Protocol


class SpeechToText(Protocol):
    """
    Converts audio input into text.
    """

    def transcribe(
        self,
        audio,
    ) -> str:
        ...


class TextToSpeech(Protocol):
    """
    Converts text into audio output.
    """

    def synthesize(
        self,
        text: str,
    ):
        ...


class NullSpeechToText:
    """
    Development implementation that does not perform
    real speech recognition yet.
    """

    def transcribe(
        self,
        audio,
    ) -> str:
        raise NotImplementedError(
            "Speech-to-text backend is not configured."
        )


class NullTextToSpeech:
    """
    Development implementation that does not perform
    real speech synthesis yet.
    """

    def synthesize(
        self,
        text: str,
    ):
        raise NotImplementedError(
            "Text-to-speech backend is not configured."
        )