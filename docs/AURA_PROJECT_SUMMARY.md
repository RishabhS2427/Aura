# AURA Project Summary

## Overview

AURA is being built as a local, modular AI assistant/agent with a reusable core that can eventually be consumed in two ways:

1. As a locally running conversational program.
2. Through an HTTP API so applications such as **Pustakam** can use the same AURA core.

The project is being developed incrementally with tests for each subsystem and a strong separation between model, training, runtime, agent, memory, tools, security, language support, and future multimodal capabilities.

---

# What We Have Completed

## 1. Project foundation

The repository has been organized into separate areas for:

```text
agents/
data/
docs/
evaluation/
language/
memory/
model/
runtime/
security/
skills/
tools/
training/
voice/
tests/
```

The project also has a documented project tree and project rules.

## 2. Indian language data foundation

AURA has language/data infrastructure for Indian languages.

The project contains parallel data for multiple languages under:

```text
data/parallel/
```

and romanized language mappings under:

```text
data/romanized/
```

Language-related code includes:

```text
language/
├── normalizer.py
├── parallel/
└── romanized/
```

The associated validators, registries, normalization logic, romanized processing, and tests are in place.

## 3. Byte-level tokenizer foundation

AURA has a custom byte-level BPE tokenizer implementation.

Main components:

```text
model/tokenizer/
├── byte_encoder.py
├── bpe.py
├── bpe_trainer.py
├── bpe_tokenizer.py
├── vocabulary.py
├── tokenizer_storage.py
└── evaluation.py
```

The tokenizer supports:

- UTF-8 byte encoding.
- BPE merge training.
- Vocabulary management.
- Tokenizer serialization/loading.
- BOS/EOS/PAD vocabulary entries.
- Multilingual text through byte-level encoding.

Tokenizer unit and integration tests have been created and passed during development.

## 4. Transformer model foundation

AURA has a custom Transformer model with a tiny configuration used for development and pipeline validation.

The current trained base checkpoint was verified with:

```text
vocab_size  = 279
max_seq_len = 128
d_model     = 128
n_heads     = 4
n_layers    = 4
ff_dim      = 512
```

The model can run autoregressive inference and has an inference abstraction in:

```text
model/inference.py
```

## 5. Training infrastructure

The training subsystem contains:

```text
training/
├── checkpoint.py
├── conversation_data.py
├── conversation_loader.py
├── data_pipeline.py
├── instruction_data.py
├── instruction_loader.py
├── multilingual_data.py
├── train_model.py
└── trainer.py
```

The training system supports:

- Training data loading.
- Tokenization and sequence creation.
- Batch creation.
- Autoregressive model training.
- Training metrics.
- Gradient clipping.
- Checkpoint saving/loading.
- Instruction/conversation data structures.

A base-model training run was successfully completed.

Example observed training result:

```text
epoch=1 step=4 loss=71.615837
epoch=2 step=8 loss=55.335705
epoch=3 step=12 loss=40.575623
```

and the following artifacts were successfully produced:

```text
models/aura_tiny.pt
models/aura_tokenizer.json
```

## 6. Conversation data model

AURA now has structured conversation objects:

```text
ConversationExample
    └── ConversationTurn[]
```

with roles such as:

```text
system
user
assistant
```

Conversation formatting uses markers such as:

```text
<|system|>
<|user|>
<|assistant|>
```

Conversation data and loader tests have been created and passed.

## 7. Response-only training mask foundation

The trainer was extended to support an optional target mask.

This allows the training objective to distinguish between:

```text
system/user context      → not a target
assistant response       → trainable target
```

The trainer validates mask shape and type and rejects an empty trainable mask.

This is the foundation for conversational fine-tuning.

## 8. Conversation training windowing foundation

The conversation data pipeline was extended so long conversations are not required to fit in one training sample.

The intended behavior is:

```text
short conversation  → one window
long conversation   → multiple overlapping windows
```

The training window size is bounded by the model's actual context capacity rather than by arbitrary conversation length.

Compatibility with the existing singular conversation-batch API was retained.

## 9. Conversation context manager

A runtime conversation manager was implemented to maintain conversation state separately from the model.

It handles:

- Conversation creation.
- Conversation IDs.
- System prompts.
- User/assistant messages.
- Prompt construction.
- Recent-message limits.
- Conversation removal/clearing.

This establishes the runtime pattern:

```text
ConversationManager
        ↓
model-ready prompt
```

## 10. Agent runtime foundation

The project has an agent layer with:

```text
AgentPlanner
AgentPlan
AgentLoop
AgentRuntime
```

The planning layer decides what actions should be taken, while execution remains in the runtime.

This separation is important for security and future LLM-based planning.

The intended agent loop is:

```text
OBSERVE
  ↓
PLAN
  ↓
ACT
  ↓
OBSERVE RESULT
  ↓
PLAN AGAIN
  ↓
FINAL RESPONSE
```

## 11. Tool system

A tool registry and tool execution system are in place.

Initial real tools were added for:

```text
calculator
current_utc_time
read_file
write_file
```

The calculator uses an AST-based evaluator rather than unrestricted `eval()`.

Filesystem operations are restricted to a configured root directory so paths cannot escape the allowed workspace.

Tool registration and runtime execution are protected by the security layer.

## 12. Security boundary

A security policy and guard are already part of the runtime design.

Allowed tools are explicitly configured rather than allowing arbitrary code execution.

The architecture intentionally avoids exposing arbitrary:

```text
shell
subprocess
arbitrary Python execution
```

as agent tools.

## 13. Persistent memory

The memory subsystem was extended beyond in-memory storage.

A file-backed persistent memory store was added so data can survive a process restart.

The intended flow is:

```text
MemoryStore
    ↓
PersistentMemoryStore
    ↓
JSON-backed storage
```

Tests cover:

- Save/load across restart.
- Delete persistence.
- Clear persistence.
- Missing memory file behavior.
- Unicode memory values.

## 14. Multimodal backend foundation

Development vision and audio encoders were added under:

```text
model/multimodal/
```

The current development backends can turn image/audio tensors into embedding sequences and can connect to a modality projector.

This establishes the plumbing for future real vision and speech models.

## 15. AURA Core runtime

A central `AURACore` abstraction was created so interfaces do not implement their own model/agent logic.

The intended architecture is:

```text
                 AURA CORE
                /         \
             LOCAL        API
               |           |
               └─────┬─────┘
                     |
                 PUSTAKAM
```

`AURACore` currently coordinates:

- Inference.
- Conversation management.
- Planning runtime.

It returns a structured `ChatResponse`.

## 16. Local conversational program

A local CLI entry point exists:

```bash
.venv/bin/python3 -m runtime.aura
```

The local program successfully starts and accepts conversational input.

Example:

```text
AURA
Type 'exit' or 'quit' to stop.

You: Hello
AURA: ...
```

The CLI is therefore wired into the real AURA core rather than having separate model logic.

---

# Current Known Problem

## Conversational response quality is not yet solved

The local program runs, but the current tiny model does **not yet behave as a reliable conversational assistant**.

Observed behavior included outputs such as:

```text
AURA: >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
```

and fallback responses such as:

```text
AURA: I don't have a useful response yet.
```

The debugging work established several facts:

- The base model loads successfully.
- The tokenizer round-trip works for normal conversation text.
- Conversation prompts are being constructed correctly.
- The first learned conversation response can be generated.
- Multi-turn generation is still unreliable.
- The current model is extremely small and trained on a very small dataset.
- The conversational fine-tuning/checkpoint generation path is not yet a completed production-quality flow.

The project should therefore **not move to API/Pustakam integration until this conversational core is stable enough to demonstrate multi-turn chat correctly**.

---

# What Is Remaining

## 1. Finish conversational training correctly

This is the immediate priority.

The remaining work is to make the existing training system produce a proper conversational checkpoint using:

```text
ConversationExample
      ↓
conversation windows
      ↓
response-only target masks
      ↓
AURATransformer
      ↓
conversational checkpoint
```

The model must be tested against actual runtime prompts, not just unit-level training checks.

## 2. End-to-end multi-turn chat validation

The acceptance test should be a real session such as:

```text
You: Hello
AURA: Hello! How can I help you?

You: My name is Rishabh.
AURA: Nice to meet you, Rishabh.

You: What is my name?
AURA: Your name is Rishabh.
```

This must work through:

```text
runtime.aura
    ↓
AURACore
    ↓
ConversationManager
    ↓
Inference
```

with no hardcoded response selection.

## 3. Improve conversation context handling

The current manager has basic message limits, but the final design should be token-budget based.

The future context pipeline should be:

```text
unlimited conversation history
          ↓
context builder
          ↓
recent/relevant context
          ↓
model max context
```

Long conversations should eventually use summarization and/or memory retrieval rather than blindly keeping every message.

## 4. Connect the LLM to agent planning

The planner currently provides planning infrastructure, but the model is not yet robustly producing structured actions.

The remaining step is:

```text
AURA model
    ↓
structured action decision
    ↓
AgentPlanner
    ↓
AgentLoop
    ↓
Tool/Skill/Memory
```

## 5. Expand useful tools

The first real tools exist, but the tool ecosystem still needs to grow carefully.

Potential next categories include:

```text
document reading
HTTP/web access
richer filesystem operations
calendar/task integrations
application-specific tools
```

Every new tool must stay behind validation, permission, timeout, and output limits.

## 6. Improve persistent memory into retrieval memory

Persistent storage exists, but intelligent memory retrieval is still missing.

The future flow is:

```text
store memories
      ↓
index metadata/content
      ↓
retrieve relevant memories
      ↓
inject only useful memories into context
```

This is required for meaningful long-term personal conversation.

## 7. Build a larger, higher-quality conversational dataset

The current conversations are tiny proof-of-concept examples.

Real conversational capability requires substantially more data and better coverage of:

- General conversation.
- Follow-up questions.
- Multi-turn reasoning.
- Clarifications.
- Refusals/safety behavior.
- Indian languages.
- Romanized Indian languages.
- Tool-use conversations.
- Memory-based conversations.

## 8. Rework tokenizer/model special-token handling for production

The tokenizer already contains BOS/EOS/PAD vocabulary entries, but the conversation protocol currently relies heavily on textual control markers.

Before serious training, the special-token path should be made explicit and consistently tested so:

```text
<|system|>
<|user|>
<|assistant|>
<|eos|>
```

have predictable behavior during encoding, masking, generation, and decoding.

## 9. Stable AURA application runtime

The various working components need to be assembled into one production-oriented runtime factory/configuration.

The target is:

```python
core = create_aura_core(...)
response = core.chat(...)
```

with the same core used by both local and API interfaces.

## 10. Local AURA quality layer

The local CLI needs better:

- Generation controls.
- Clean stopping.
- Error reporting.
- Conversation reset commands.
- Optional verbose/debug mode.
- Model/checkpoint selection.

## 11. HTTP API

Only after local conversational behavior is stable should the API be added.

Initial API target:

```text
GET  /v1/health
POST /v1/conversations
GET  /v1/conversations/{id}
DELETE /v1/conversations/{id}
POST /v1/chat
```

The API must call the same `AURACore` used by the local program.

## 12. Streaming API

After basic chat works:

```text
POST /v1/chat/stream
```

should support incremental response delivery for a better Pustakam experience.

## 13. Pustakam integration

A thin Pustakam client/SDK should be created so Pustakam does not need to know AURA's internal implementation.

Target architecture:

```text
Pustakam
   ↓
AURAClient
   ↓
AURA API
   ↓
AURACore
```

## 14. API security and production hardening

Before exposing AURA outside localhost, add:

```text
authentication
authorization
HTTPS
rate limiting
request size limits
conversation isolation
audit logging
tool permission enforcement
```

## 15. Real speech stack

The current audio encoder is only the backend foundation.

A complete voice assistant still needs:

```text
microphone
    ↓
speech-to-text
    ↓
AURA
    ↓
text-to-speech
    ↓
speaker
```

## 16. Real vision stack

The current vision encoder is also a foundation.

A useful vision system still needs a trained vision-language path capable of semantic image understanding.

## 17. Evaluation system

AURA needs dedicated evaluation for:

```text
language quality
conversation quality
memory accuracy
tool-selection accuracy
tool-execution safety
multilingual quality
latency
context retention
```

The existing tests prove software behavior, but they do not yet measure the quality of the trained model at a meaningful scale.

## 18. Production model training

The current tiny model and tiny datasets are primarily for validating the architecture.

A useful AURA requires:

```text
larger model
larger multilingual corpus
clean instruction data
conversation data
deduplication
validation/evaluation
checkpoint selection
```

---

# Recommended Remaining Order

The safest order from the current state is:

```text
CURRENT
  │
  ├── 1. Fix conversational training
  │
  ├── 2. Prove multi-turn local chat
  │
  ├── 3. Improve context/token-budget handling
  │
  ├── 4. Connect model → agent planning
  │
  ├── 5. Improve memory retrieval
  │
  ├── 6. Build/expand real conversation datasets
  │
  ├── 7. Stabilize AURA Core
  │
  ├── 8. Finish local AURA experience
  │
  ├── 9. Build HTTP API
  │
  ├── 10. Add API streaming
  │
  ├── 11. Integrate Pustakam
  │
  ├── 12. Security hardening
  │
  ├── 13. Real voice
  │
  ├── 14. Real vision
  │
  └── 15. Production-scale training/evaluation
```

---

# Current Architecture Target

```text
                         ┌──────────────────┐
                         │     Pustakam     │
                         └────────┬─────────┘
                                  │
                               HTTP/API
                                  │
                         ┌────────▼─────────┐
                         │     AURA API     │
                         └────────┬─────────┘
                                  │
                    ┌─────────────▼─────────────┐
                    │         AURA CORE         │
                    │                           │
                    │ Conversation Manager      │
                    │ Model / Inference         │
                    │ Agent Planner             │
                    │ Agent Runtime             │
                    │ Memory                    │
                    │ Skills                    │
                    │ Tools                     │
                    │ Security                  │
                    └────────────┬──────────────┘
                                 │
                            Local CLI
                                 │
                           Voice / Vision
```

The key architectural rule is:

> **One AURA Core, multiple interfaces.**

The local program and API should never implement separate AI/agent logic.

---

# Current Project Status

```text
Foundation                         ✅
Language infrastructure            ✅
Tokenizer                          ✅
Transformer                        ✅
Base training                      ✅
Conversation data                  ✅
Response-only masking              ✅
Conversation windowing             ✅
Context manager                    ✅
Agent planner/runtime              ✅
Real tools                         ✅
Security boundary                  ✅
Persistent memory                  ✅
Vision/audio foundation            ✅
AURA Core                          ✅
Local CLI                          ✅

Reliable multi-turn AI chat        🟡
LLM-driven agent planning           ⬜
Advanced memory retrieval          ⬜
Large-scale model training         ⬜
HTTP API                           ⬜
Pustakam integration               ⬜
Streaming                          ⬜
Production security                ⬜
Real voice                         ⬜
Real vision                        ⬜
```

# Immediate Goal

**Do not move to Step 51/API yet.**

First make the current local AURA conversation genuinely work for multiple turns using the real model and the existing runtime.

The first acceptance milestone is:

```text
You: Hello
AURA: Hello! How can I help you?

You: My name is Rishabh.
AURA: Nice to meet you, Rishabh.

You: What is my name?
AURA: Your name is Rishabh.
```

Once this works reliably without hardcoded answers, the project is ready to proceed to the API/Pustakam layer.

---

## Note on the current development model

The current tiny model and small conversation dataset are **proof-of-concept infrastructure**, not a final ChatGPT-level model. Passing software tests proves the implementation is wired correctly; it does not by itself prove that the model has learned broad conversational intelligence.

The project therefore has two separate goals:

```text
Software correctness       → tests / runtime integration
Model capability           → data / training / evaluation
```

Both must be completed for AURA to become a genuinely useful conversational AI agent.
