import torch

from model.inference import AURAInference
from model.layers.transformer import (
    AURATransformer,
)
from model.layers.transformer_config import (
    TransformerConfig,
)
from model.tokenizer.bpe_tokenizer import (
    BPETokenizer,
)
from memory.memory import MemoryStore
from runtime.agent_loop import AgentLoop
from runtime.agent_runtime import AgentRuntime
from runtime.aura_core import AURACore
from runtime.conversation_manager import (
    ConversationManager,
)
from runtime.planning_runtime import (
    PlanningRuntime,
)
from security.guard import SecurityGuard
from security.policy import SecurityPolicy
from skills.registry import SkillRegistry
from tools.registry import ToolRegistry


def create_core() -> AURACore:
    tokenizer = BPETokenizer.train(
        texts=[
            "Hello",
            "Hello there",
            "You are AURA.",
            "<|system|>",
            "<|user|>",
            "<|assistant|>",
        ],
        num_merges=10,
    )

    config = TransformerConfig(
        vocab_size=tokenizer.vocabulary.size,
        max_seq_len=64,
        d_model=64,
        n_heads=4,
        n_layers=2,
        ff_dim=256,
        dropout=0.0,
    )

    model = AURATransformer(
        config
    )

    inference = AURAInference(
        model=model,
        tokenizer=tokenizer,
        device=torch.device("cpu"),
    )

    runtime = AgentRuntime(
        memory=MemoryStore(),
        skills=SkillRegistry(),
        tools=ToolRegistry(),
        security_guard=SecurityGuard(
            SecurityPolicy(
                allowed_tools=frozenset(),
                allowed_skills=frozenset(),
            )
        ),
    )

    planning_runtime = PlanningRuntime(
        planner=__import__(
            "agents.planner",
            fromlist=["AgentPlanner"],
        ).AgentPlanner(
            lambda prompt, context: []
        ),
        agent_loop=AgentLoop(runtime),
    )

    return AURACore(
        inference=inference,
        conversations=ConversationManager(),
        planning_runtime=planning_runtime,
    )


def test_create_conversation() -> None:
    core = create_core()

    core.create_conversation(
        "test-1"
    )

    conversation = (
        core.conversations.get(
            "test-1"
        )
    )

    assert (
        conversation.conversation_id
        == "test-1"
    )


def test_chat_returns_response() -> None:
    core = create_core()

    core.create_conversation(
        "test-1"
    )

    response = core.chat(
        conversation_id="test-1",
        message="Hello",
        max_new_tokens=2,
    )

    assert (
        response.conversation_id
        == "test-1"
    )

    assert isinstance(
        response.response,
        str,
    )


def test_chat_adds_messages() -> None:
    core = create_core()

    core.create_conversation(
        "test-1"
    )

    core.chat(
        "test-1",
        "Hello",
        max_new_tokens=2,
    )

    conversation = (
        core.conversations.get(
            "test-1"
        )
    )

    assert len(
        conversation.messages
    ) == 2

    assert (
        conversation.messages[0].role
        == "user"
    )

    assert (
        conversation.messages[1].role
        == "assistant"
    )

def test_empty_generated_response_does_not_break_conversation(
) -> None:
    core = create_core()

    core.create_conversation(
        "test-empty"
    )

    core.inference.generate_token_ids = (
        lambda prompt_token_ids, max_new_tokens, **_: (
            prompt_token_ids
        )
    )

    response = core.chat(
        conversation_id="test-empty",
        message="Hello",
        max_new_tokens=2,
    )

    assert response.response == (
        "I don't have a useful response yet."
    )

    conversation = (
        core.conversations.get(
            "test-empty"
        )
    )

    assert (
        conversation.messages[-1].content
        == "I don't have a useful response yet."
    )

def test_extract_response() -> None:
    result = AURACore._extract_response(
        prompt=(
            "<|user|>\n"
            "Hello\n"
            "<|assistant|>"
        ),
        generated=(
            "<|user|>\n"
            "Hello\n"
            "<|assistant|>\n"
            "Hi there!"
        ),
    )

    assert result == "Hi there!"

def test_extract_empty_response() -> None:
    result = AURACore._extract_response(
        prompt="hello",
        generated="hello",
    )

    assert result == ""


def test_chat_reserves_context_for_generation() -> None:
    core = create_core()

    core.create_conversation("test-context")

    observed = {}

    def generate_token_ids(
        prompt_token_ids,
        max_new_tokens,
        context_window_stride,
    ):
        observed["prompt_tokens"] = len(prompt_token_ids)
        observed["max_new_tokens"] = max_new_tokens
        observed["context_window_stride"] = context_window_stride

        return prompt_token_ids + core.inference.tokenizer.encode(
            "Hi!<|end|>"
        )

    core.inference.generate_token_ids = generate_token_ids

    response = core.chat(
        conversation_id="test-context",
        message="Hello " * 30,
        max_new_tokens=20,
    )

    assert observed["prompt_tokens"] > core.inference.model.config.max_seq_len
    assert observed["max_new_tokens"] == 20
    assert observed["context_window_stride"] == 63
    assert response.response == "Hi!"
