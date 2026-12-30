# ReACT Agent Plugin for i-cag

Optional, stdlib-only multi-step ReACT orchestrator that explores OKF-KB concept graphs on demand (Cold RAG) while emitting structured `StepEvent` updates at every reasoning step for both end users and debugging.

Core `pyproject.toml` runtime dependencies and `src/cag_gateway/` are unchanged.

## Modules

| Module | Purpose |
| --- | --- |
| [`events.py`](events.py) | `StepEvent` schema, user/debug Japanese formatters, `ConsoleEventRenderer` (immediate `flush=True`), and `JsonlTraceWriter`. |
| [`tools.py`](tools.py) | `ToolRegistry`, `ToolSpec`, `ToolResult`, and `OkfKbToolkit` (`search_kb`, `get_concept`, `expand_links`) reusing [`plugins/knowledge-shelf`](../knowledge-shelf/). FTO/patent concepts are excluded by default (`exclude_fto=True`). |
| [`llm.py`](llm.py) | `LLMClient` protocol, JSON Schema `response_format` builder, and `LlamaHttpClient` (defaults to `slot=1`, `cache_prompt=False` to protect `chat_slot=0`). |
| [`agent.py`](agent.py) | `ReactAgent` (`run_iter` / `run`), JSON recovery & 1-shot retry, duplicate-action guard, unknown-tool guard, scratchpad budget compaction, timeout/max-steps synthesis fallback. |
| [`cli.py`](cli.py) | Standalone CLI runner supporting normal live output, `--debug` diagnostics, and `--trace-out` JSONL logging. |
| [`_kb_loader.py`](_kb_loader.py) | `importlib` loader for sibling `plugins/knowledge-shelf` modules without mutating `sys.path`. |

## Event Types (`StepEvent.kind`)

- `run_start`: question, `max_steps`, `tool_names`, `kb_concept_count`
- `step_start`: step counter start
- `thought_action`: emitted immediately after each LLM inference (`thought`, `action`, `action_input`, `elapsed_ms`, `prompt_n`, `predicted_n`, `parse_mode`, `raw_output`)
- `observation`: emitted immediately after each tool call (`summary`, `content`, `chars`, `truncated`, `elapsed_ms`, `meta`)
- `guard`: `duplicate_action`, `parse_retry`, `parse_error`, `unknown_tool`, `budget_trimmed`, `timeout`
- `final_answer`: final grounded answer, `citations`, `visited_concepts`, `stop_reason`, `total_steps`, `total_ms`

## CLI Usage

```bash
# Normal step-by-step display
python3 plugins/react-agent/cli.py \
  --kb-root /path/to/okf-kb \
  --question "KVキャッシュとPrefix Cacheの関係を教えて"

# Debug display + JSONL trace
python3 plugins/react-agent/cli.py \
  --kb-root /path/to/okf-kb \
  --question "KVキャッシュとPrefix Cacheの関係を教えて" \
  --max-steps 4 \
  --debug \
  --trace-out ./react_trace.jsonl
```

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `REACT_KB_ROOT` | unset | Default OKF-KB root path for `cli.py`. |
| `REACT_LLAMA_URL` | `http://127.0.0.1:8086` | `llama-server` base URL. |
| `REACT_LLAMA_SLOT` | `1` | Inference slot index (`1` keeps `chat_slot=0` untouched). |
| `REACT_ENABLE_THINKING` | `false` | Sets `chat_template_kwargs.enable_thinking`. |
| `REACT_REQUEST_TIMEOUT_SEC` | `120` | Per-request HTTP timeout in seconds. |

## Testing

All tests are offline stdlib-only (`unittest`, no network or real model):

```bash
python3 -m unittest discover -s plugins/react-agent -p "test_*.py" -v
```
