import uuid
from pathlib import Path

from runtime.factory import create_aura_core


def run() -> None:
    print("AURA")
    print("Type 'exit' or 'quit' to stop.")
    print()

    project_root = Path(__file__).resolve().parent.parent
    models_directory = project_root / "models"

    conversational_checkpoint = models_directory / (
        "aura_conversation.pt"
    )

    checkpoint_path = (
        str(conversational_checkpoint)
        if conversational_checkpoint.is_file()
        else str(models_directory / "aura_tiny.pt")
    )

    core = create_aura_core(
        checkpoint_path=checkpoint_path,
        tokenizer_path=str(
            models_directory / "aura_tokenizer.json"
        ),
        memory_path=str(
            project_root / "data/memory/memory.json"
        ),
        filesystem_root=str(
            project_root / "data/workspace"
        ),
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
