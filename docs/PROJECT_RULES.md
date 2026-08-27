# AURA Project Rules

## Core Goals

1. Build our own language model architecture.
2. Build our own training pipeline.
3. Support multilingual text from the beginning.
4. Run locally on Apple Silicon during development.
5. Keep the model layer independent from the agent/runtime layer.
6. Avoid hard dependency on third-party AI runtimes.
7. Measure performance instead of guessing.
8. Every major component must have tests.
9. Security must be designed before autonomous computer access.
10. New capabilities should be addable without modifying the core.

## Development Philosophy

Learn every component before abstracting it.

* Build small.
* Measure.
* Test.
* Understand.
* Then scale.

## Initial Hardware

* Apple Silicon Mac
* 32 GB unified memory

## Initial Frameworks

* PyTorch
* MLX

## Future Model Architecture

* Tokenizer
* Transformer
* Training
* Inference
* Instruction tuning
* Multilingual capability
* Tool calling
* Agent runtime
* Memory
* Skills
* Voice (Tony stark ai jarvis) 