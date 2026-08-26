import uuid

from runtime.factory import create_aura_core


def run() -> None:
    print("AURA")
    print("Type 'exit' or 'quit' to stop.")
    print()

    core = create_aura_core(
        checkpoint_path="models/aura_tiny.pt",
        tokenizer_path="models/aura_tokenizer.json",
    )

    conversation_id = str(
        uuid.uuid4()
    )

    core.create_conversation(
        conversation_id=conversation_id,
        system_prompt=(
            "You are AURA, a helpful AI assistant."
        ),
    )

    while True:
        try:
            user_input = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        user_input = user_input.strip()

        if not user_input:
            continue

        if user_input.lower() in {
            "exit",
            "quit",
        }:
            break

        try:
            response = core.chat(
                conversation_id=conversation_id,
                message=user_input,
                max_new_tokens=50,
            )

            print(
                "AURA: {}".format(
                    response.response
                )
            )

        except Exception as exc:
            print(
                "AURA Error: {}".format(
                    exc
                )
            )


if __name__ == "__main__":
    run()