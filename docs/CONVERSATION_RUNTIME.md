# Conversation Runtime Fix

## Resolved failure path

The original CLI loaded a base-language-model checkpoint that had not
been conversationally fine-tuned. Even after conversation data support
was added, the runtime and training representations did not match:

1. Training expected a newline after `<|assistant|>`, while runtime
   generated immediately after the marker.
2. Assistant turns had no explicit learned stopping boundary, so greedy
   decoding continued into garbage tokens.
3. Prompts exceeding 128 tokens stopped generation instead of using the
   same overlapping windows used during training.
4. Arbitrary byte-level output could fail UTF-8 decoding and crash a
   conversation.

## Current flow

Conversation examples and runtime prompts now use this shared protocol:

```text
<|user|>
Hello.
<|assistant|>
Hello!
<|end|>
```

`<|end|>` is trained as part of the assistant target, then stripped from
the response returned to the user. Long conversations use the same
127-token overlap stride during inference as the conversation training
pipeline. Byte decoding replaces invalid sequences instead of raising.

## Training and running

Build the conversational artifact with:

```bash
.venv/bin/python3 -m training.conversation_training
```

This writes `models/aura_conversation.pt`. The CLI automatically uses
that file when present:

```bash
.venv/bin/python3 -m runtime.aura
```

The included tiny dataset validates the training/runtime path and its
English multi-turn sample. It is intentionally too small to provide
general-purpose assistant quality; expanding diverse conversation data
remains necessary before treating AURA as a general LLM.
