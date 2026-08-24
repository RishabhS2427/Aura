# AURA Project Tree

```text
.
├── tools/
├── memory/
├── touch/
├── security/
├── training/
├── runtime/
├── agents/
├── docs/
│   ├── PROJECT_RULES.md
│   └── 01_m5_gpu_test.py
├── voice/
├── evaluation/
├── skills/
├── model/
│   └── tokenizer/
│       ├── tokenizer_storage.py
│       ├── byte_encoder.py
│       ├── bpe_trainer.py
│       ├── bpe_tokenizer.py
│       ├── vocabulary.py
│       ├── bpe.py
│       └── evaluation.py
├── language/
│   ├── __init__.py
│   ├── normalizer.py
│   ├── parallel/
│   │   ├── validator.py
│   │   ├── registry.py
│   │   ├── __init__.py
│   │   ├── model.py
│   │   └── loader.py
│   └── romanized/
│       ├── registry.py
│       ├── __init__.py
│       ├── mapping_loader.py
│       ├── phonetic.py
│       ├── romanized_engine.py
│       └── normalization_result.py
├── data/
│   ├── indian_languages.py
│   ├── language.py
│   ├── language_data_validator.py
│   ├── romanized/
│   │   ├── as.json
│   │   ├── bn.json
│   │   ├── brx.json
│   │   ├── doi.json
│   │   ├── en-in.json
│   │   ├── gu.json
│   │   ├── hi.json
│   │   ├── kn.json
│   │   ├── kok.json
│   │   ├── ks.json
│   │   ├── mai.json
│   │   ├── ml.json
│   │   ├── mni.json
│   │   ├── mr.json
│   │   ├── ne.json
│   │   ├── or.json
│   │   ├── pa.json
│   │   ├── sa.json
│   │   ├── sat.json
│   │   ├── sd.json
│   │   ├── ta.json
│   │   ├── te.json
│   │   └── ur.json
│   └── parallel/
│       ├── __init__.py
│       ├── as.jsonl
│       ├── bn.jsonl
│       ├── brx.jsonl
│       ├── doi.jsonl
│       ├── en-in.jsonl
│       ├── gu.jsonl
│       ├── hi.jsonl
│       ├── kn.jsonl
│       ├── kok.jsonl
│       ├── ks.jsonl
│       ├── mai.jsonl
│       ├── ml.jsonl
│       ├── mni.jsonl
│       ├── mr.jsonl
│       ├── ne.jsonl
│       ├── or.jsonl
│       ├── pa.jsonl
│       ├── sa.jsonl
│       ├── sat.jsonl
│       ├── sd.jsonl
│       ├── ta.jsonl
│       ├── te.jsonl
│       └── ur.jsonl
├── tests/
│   ├── run_tests.py
│   ├── language/
│   │   ├── test_normalizer.py
│   │   ├── test_romanized_engine.py
│   │   ├── test_normalization_result.py
│   │   ├── test_mapping_loader.py
│   │   ├── test_parallel_registry.py
│   │   ├── test_romanized_registry.py
│   │   ├── test_phonetic.py
│   │   ├── test_language_data_validator.py
│   │   ├── test_parallel_data.py
│   │   └── test_romanized_normalization.py
│   ├── model/
│   │   └── tokenizer/
│   │       ├── test_vocabulary.py
│   │       ├── test_bpe_tokenizer.py
│   │       ├── test_tokenizer_storage.py
│   │       ├── test_bpe.py
│   │       ├── test_byte_encoder.py
│   │       └── test_bpe_trainer.py
│   └── data/
│       ├── test_indian_language_consistency.py
│       ├── test_indian_languages.py
│       └── test_language.py
├── .gitignore
├── .idea/
├── .git/
├── .pytest_cache/
└── .venv/
```

## Architecture Rules

- Keep the existing project structure and filenames.
- Do not rename, move, or delete existing files unless explicitly requested.
- Use `RomanizedNormalizerEngine` as the generic Romanized normalizer.
- Do not create separate `HindiRomanizedNormalizer`, `MarathiRomanizedNormalizer`, etc.
- Keep language-specific Romanized behavior in JSON/data configuration.
- Keep the public `normalize_romanized()` API unless explicitly changed.
- Keep tokenizer implementation under `model/tokenizer/`.
- Keep tokenizer tests under `tests/model/tokenizer/`.
- Extend existing files when the required functionality already has a home.
- Add new files only when genuinely required.
