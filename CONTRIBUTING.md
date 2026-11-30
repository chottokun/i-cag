# Contributing to `cag-memory-gateway` (`i-cag`)

Thank you for your interest in contributing!

## Development Setup

Python 3.12+ and [uv](https://docs.astral.sh/uv/) are required:

```bash
uv sync
```

## Quality Checks (Must Pass Before Opening a PR)

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest -v --cov --cov-report=term-missing --cov-fail-under=85
```

## Architectural Invariants

Please preserve the following core invariants in all changes:

1. **Strict Slot Separation**: All chat completions, snapshots (`save`/`restore`/`erase`), and Dreaming pre-warm calls must target `chat_slot`; fact extraction and Dreaming LLM consolidation must target `extract_slot`.
2. **User-Only Fact Extraction**: Never pass assistant replies into the fact extractor to prevent hallucination feedback loops.
3. **No Import-Time Side Effects**: Do not instantiate the FastAPI app or create data directories at module import time; use `create_app()`.
