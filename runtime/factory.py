from pathlib import Path
from typing import Optional

import torch

from memory.memory import MemoryStore
from memory.persistent_store import (
    PersistentMemoryStore,
)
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
from model.tokenizer.tokenizer_storage import (
    TokenizerStorage,
)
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
from tools.default_tools import (
    register_default_tools,
)
from tools.registry import ToolRegistry


def create_aura_core(
    checkpoint_path: str,
    tokenizer_path: str,
    memory_path: str = (
        "data/memory/memory.json"
    ),
    filesystem_root: str = (
        "data/workspace"
    ),
    device: Optional[
        torch.device
    ] = None,
) -> AURACore:
    device = (
        device
        if device is not None
        else torch.device("cpu")
    )

    tokenizer = TokenizerStorage.load(
        tokenizer_path
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    config_data = checkpoint["config"]

    config = TransformerConfig(
        vocab_size=config_data["vocab_size"],
        max_seq_len=config_data["max_seq_len"],
        d_model=config_data["d_model"],
        n_heads=config_data["n_heads"],
        n_layers=config_data["n_layers"],
        ff_dim=config_data["ff_dim"],
    )

    model = AURATransformer(
        config
    )

    model.load_state_dict(
        checkpoint["model_state"]
    )

    model.to(device)

    inference = AURAInference(
        model=model,
        tokenizer=tokenizer,
        device=device,
    )

    memory_store = MemoryStore(
        persistent_store=(
            PersistentMemoryStore(
                memory_path
            )
        )
    )

    tools = ToolRegistry()

    register_default_tools(
        registry=tools,
        filesystem_root=filesystem_root,
    )

    skills = SkillRegistry()

    security_policy = SecurityPolicy(
        allowed_tools=frozenset({
            "calculator",
            "current_utc_time",
            "read_file",
            "write_file",
        }),
        allowed_skills=frozenset(),
        allow_memory_read=True,
        allow_memory_write=True,
    )

    agent_runtime = AgentRuntime(
        memory=memory_store,
        skills=skills,
        tools=tools,
        security_guard=SecurityGuard(
            security_policy
        ),
    )

    agent_loop = AgentLoop(
        agent_runtime
    )

    # Step 45 planner infrastructure is kept here.
    # Actual LLM-based planning will be connected next.
    from agents.planner import AgentPlanner

    planner = AgentPlanner(
        lambda prompt, context: []
    )

    planning_runtime = PlanningRuntime(
        planner=planner,
        agent_loop=agent_loop,
    )

    conversations = (
        ConversationManager()
    )

    return AURACore(
        inference=inference,
        conversations=conversations,
        planning_runtime=planning_runtime,
    )