from dataclasses import dataclass
from typing import Any, Optional

from voice.session import SpeechToText, TextToSpeech


@dataclass(frozen=True)
class VoiceResponse:
    """
    Result of one voice interaction.
    """

    input_text: str
    response_text: str
    audio: Optional[Any] = None


class VoiceSession:
    """
    Coordinates speech input/output around an AURA
    text-processing callback.

    The callback receives transcribed text and returns
    AURA's text response.
    """

    def __init__(
        self,
        speech_to_text: SpeechToText,
        text_to_speech: TextToSpeech,
        response_handler,
    ) -> None:
        if not callable(response_handler):
            raise TypeError(
                "response_handler must be callable."
            )

        self.speech_to_text = (
            speech_to_text
        )
        self.text_to_speech = (
            text_to_speech
        )
        self.response_handler = (
            response_handler
        )

    def process(
        self,
        audio,
    ) -> VoiceResponse:
        input_text = self.speech_to_text.transcribe(
            audio
        )

        if not input_text.strip():
            raise ValueError(
                "Speech transcription is empty."
            )

        response_text = self.response_handler(
            input_text
        )

        if not isinstance(
            response_text,
            str,
        ):
            raise TypeError(
                "response_handler must return a string."
            )

        output_audio = (
            self.text_to_speech.synthesize(
                response_text
            )
        )

        return VoiceResponse(
            input_text=input_text,
            response_text=response_text,
            audio=output_audio,
        )