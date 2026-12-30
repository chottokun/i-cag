# ReACT Agent Plugin for i-cag

Optional, stdlib-only multi-step ReACT orchestrator that explores OKF-KB concept graphs on demand (Cold RAG) while emitting structured `StepEvent` updates at every reasoning step for both end users and debugging.

Core `pyproject.toml` runtime dependencies and `src/cag_gateway/` are unchanged.

## Modules

| Module | Purpose |
| --- | --- |
| [`events.py`](events.py) | `StepEvent` schema, user/debug Japanese formatters, `ConsoleEventRenderer` (immediate `flush=True`), and `JsonlTraceWriter`. |
| [`tools.py`](tools.py) | `ToolRegistry`, `ToolSpec`, `ToolResult`, and `OkfKbToolkit` (`search_kb`, `get_concept` defaulting to `compact` + capped title links, `expand_links`, `follow_links`) reusing [`plugins/knowledge-shelf`](../knowledge-shelf/). FTO/patent concepts are excluded by default (`exclude_fto=True`). |
| [`graph_map.py`](graph_map.py) | Deterministic seed-and-expand graph map builder (`GraphMapConfig`, `GraphMapResult`, `build_graph_map`, `format_graph_map_markdown`) requiring no LLM: BM25 seed search + 1–2 hop BFS expansion → structured Markdown (`中心概念` / `周辺・関連概念` / `関係・構造マップ` / `参照概念`). FTO/patent concepts remain excluded. |
| [`llm.py`](llm.py) | `LLMClient` protocol, JSON Schema `response_format` builder, and `LlamaHttpClient` (defaults to `slot=1`, `cache_prompt=True` on `slot != 0` for prefix reuse without touching `chat_slot=0`, and `reasoning_content` / `finish_reason` capture). |
| [`agent.py`](agent.py) | `ReactAgent` (`run_iter` / `run`), append-only prefix-stable history with automatic compression of old steps, JSON repair/truncation recovery & 1-shot retry, `reasoning_content` fallback + auto token-budget bump under `--thinking`, duplicate-action/unknown-tool guards, step output cap guidance, and structured survey-map synthesis (`中心概念` / `周辺・関連概念` / `関係・構造マップ` / `参照概念`). |
| [`cli.py`](cli.py) | Standalone CLI runner supporting `--map` deterministic graph-map mode (no LLM), normal live ReACT output, `--debug` diagnostics, `--trace-out` JSONL logging, `--request-timeout`, `--timeout`, `--step-max-tokens`, and `--no-cache-prompt`. |
| [`_kb_loader.py`](_kb_loader.py) | `importlib` loader for sibling `plugins/knowledge-shelf` modules without mutating `sys.path`. |

## Event Types (`StepEvent.kind`)

- `run_start`: question, `max_steps`, `tool_names`, `kb_concept_count`
- `step_start`: step counter start
- `thought_action`: emitted immediately after each LLM inference (`thought`, `action`, `action_input`, `elapsed_ms`, `prompt_n`, `predicted_n`, `parse_mode`, `finish_reason`, `reasoning_content`, `raw_output`)
- `observation`: emitted immediately after each tool call (`summary`, `content`, `chars`, `truncated`, `elapsed_ms`, `meta`)
- `guard`: `duplicate_action`, `completion_rejected`, `parse_retry`, `parse_error`, `thinking_truncated`, `unknown_tool`, `budget_trimmed`, `timeout`
- `final_answer`: final grounded answer, `citations`, `visited_concepts`, `stop_reason`, `total_steps`, `total_ms`

## CLI Usage

```bash
# Deterministic graph map mode (no LLM required)
python3 plugins/react-agent/cli.py \
  --kb-root /path/to/okf-kb \
  --question "KVキャッシュとPrefix Cacheの関係を教えて" \
  --map

# Normal step-by-step display
python3 plugins/react-agent/cli.py \
  --kb-root /path/to/okf-kb \
  --question "KVキャッシュとPrefix Cacheの関係を教えて"

# Debug display + JSONL trace (with custom timeouts for CPU inference)
python3 plugins/react-agent/cli.py \
  --kb-root /path/to/okf-kb \
  --question "KVキャッシュとPrefix Cacheの関係を教えて" \
  --max-steps 4 \
  --request-timeout 300 \
  --timeout 600 \
  --debug \
  --trace-out ./react_trace.jsonl
```

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `REACT_KB_ROOT` | unset | Default OKF-KB root path for `cli.py`. |
| `REACT_LLAMA_URL` | `http://127.0.0.1:8086` | `llama-server` base URL. |
| `REACT_LLAMA_SLOT` | `1` | Inference slot index (`1` keeps `chat_slot=0` untouched). |
| `REACT_CACHE_PROMPT` | `true` (`slot != 0`) / `false` (`slot == 0`) | Reuse slot KV prefix across steps (`--no-cache-prompt` disables). |
| `REACT_ENABLE_THINKING` | `false` | Sets `chat_template_kwargs.enable_thinking` (auto-bumps step/final token budget to 2048). |
| `REACT_REQUEST_TIMEOUT_SEC` | `300` | Per-request HTTP timeout in seconds. |

## Testing

All tests are offline stdlib-only (`unittest`, no network or real model):

```bash
python3 -m unittest discover -s plugins/react-agent -p "test_*.py" -v
```
