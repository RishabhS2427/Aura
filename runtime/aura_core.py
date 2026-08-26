from dataclasses import dataclass
from typing import Optional

import torch

from model.inference import AURAInference
from runtime.conversation_manager import (
    ConversationManager,
)
from runtime.planning_runtime import (
    PlanningRuntime,
)


@dataclass(frozen=True)
class ChatResponse:
    conversation_id: str
    response: str


class AURACore:
    """
    Central runtime for AURA.

    All user-facing interfaces such as CLI and HTTP API
    should communicate through this class.
    """

    def __init__(
        self,
        inference: AURAInference,
        conversations: ConversationManager,
        planning_runtime: PlanningRuntime,
    ) -> None:
        self.inference = inference
        self.conversations = conversations
        self.planning_runtime = planning_runtime

    def create_conversation(
        self,
        conversation_id: str,
        system_prompt: str = (
            "You are AURA, a helpful AI assistant."
        ),
    ) -> None:
        self.conversations.create(
            conversation_id=conversation_id,
            system_prompt=system_prompt,
        )

    def chat(
        self,
        conversation_id: str,
        message: str,
        max_new_tokens: int = 50,
    ) -> ChatResponse:
        if not message.strip():
            raise ValueError(
                "message cannot be empty."
            )

        conversation = self.conversations.get(
            conversation_id
        )

        self.conversations.add_message(
            conversation_id,
            "user",
            message,
        )

        prompt = self.conversations.build_prompt(
            conversation_id
        )

        generated = self.inference.generate(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
        )

        assistant_response = self._extract_response(
            prompt=prompt,
            generated=generated,
        )

        if not assistant_response.strip():
            assistant_response = (
                "I don't have a useful response yet."
            )

        self.conversations.add_message(
            conversation_id,
            "assistant",
            assistant_response,
        )

        return ChatResponse(
            conversation_id=conversation.conversation_id,
            response=assistant_response,
        )

    @staticmethod
    def _extract_response(
            prompt: str,
            generated: str,
    ) -> str:
        if not generated:
            return ""

        response = generated

        if response.startswith(prompt):
            response = response[len(prompt):]

        if "<|assistant|>" in response:
            response = response.split(
                "<|assistant|>",
                1,
            )[1]

        for stop_marker in (
                "<|user|>",
                "<|system|>",
                "<|assistant|>",
        ):
            if stop_marker in response:
                response = response.split(
                    stop_marker,
                    1,
                )[0]

        return response.strip()