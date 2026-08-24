from model.tokenizer.evaluation import TokenizerEvaluator


class FakeTokenizer:

    def encode(self, text: str):
        return list(text)


def test_tokenizer_evaluation() -> None:
    evaluator = TokenizerEvaluator(
        FakeTokenizer()
    )

    metrics = evaluator.evaluate(
        language_code="hi",
        samples=[
            "नमस्ते",
            "आप कैसे हैं",
        ],
    )

    assert metrics.language_code == "hi"
    assert metrics.sample_count == 2
    assert metrics.total_characters > 0
    assert metrics.total_tokens > 0


def test_characters_per_token() -> None:
    evaluator = TokenizerEvaluator(
        FakeTokenizer()
    )

    metrics = evaluator.evaluate(
        language_code="hi",
        samples=["नमस्ते"],
    )

    assert metrics.characters_per_token > 0
