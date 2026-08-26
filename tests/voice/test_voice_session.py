from voice.speech import VoiceSession


class FakeSpeechToText:
    def transcribe(
        self,
        audio,
    ) -> str:
        return "hello"


class FakeTextToSpeech:
    def synthesize(
        self,
        text: str,
    ):
        return {
            "text": text,
        }


def test_voice_session() -> None:
    session = VoiceSession(
        speech_to_text=FakeSpeechToText(),
        text_to_speech=FakeTextToSpeech(),
        response_handler=lambda text: (
            "Hello from AURA."
        ),
    )

    result = session.process(
        b"fake-audio"
    )

    assert result.input_text == "hello"

    assert (
        result.response_text
        == "Hello from AURA."
    )

    assert result.audio == {
        "text": "Hello from AURA.",
    }


def test_voice_session_rejects_empty_transcription() -> None:
    class EmptySpeechToText:
        def transcribe(
            self,
            audio,
        ) -> str:
            return ""

    session = VoiceSession(
        speech_to_text=EmptySpeechToText(),
        text_to_speech=FakeTextToSpeech(),
        response_handler=lambda text: "response",
    )

    try:
        session.process(
            b"fake-audio"
        )
        assert False
    except ValueError:
        assert True