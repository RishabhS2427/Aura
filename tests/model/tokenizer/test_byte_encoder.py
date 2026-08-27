from model.tokenizer.byte_encoder import ByteEncoder

def test_english() -> None:
    tokenizer = ByteEncoder()

    text = "Hello"

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    assert decoded == text

def test_hindi() -> None:
    tokenizer = ByteEncoder()

    text = "नमस्ते"

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    assert decoded == text

def test_hinglish() -> None:
    tokenizer = ByteEncoder()

    text = "Jarvis, kal Pustakam ka build run karo."

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    assert decoded == text

def test_multilingual() -> None:
    tokenizer = ByteEncoder()

    texts = [
        "Hello world",
        "नमस्ते दुनिया",
        "मराठी भाषा",
        "வணக்கம்",
        "你好世界",
        "こんにちは",
        "مرحبا",
        "Привет",
    ]

    for text in texts:
        encoded = tokenizer.encode(text)
        decoded = tokenizer.decode(encoded)

        assert decoded == text

def test_byte_encoder() -> None:
    tokenizer = ByteEncoder()

    text = "Hello नमस्ते"

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    print("Original:", text)
    print("Encoded:", encoded)
    print("Decoded:", decoded)


def test_decode_invalid_utf8_replaces_malformed_bytes() -> None:
    tokenizer = ByteEncoder()

    assert tokenizer.decode([0xFF]) == "\ufffd"
