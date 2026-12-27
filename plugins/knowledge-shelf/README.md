# Knowledge Shelf Plugin for i-cag

Optional, stdlib-first modules for turning structured knowledge bases into budgeted excerpts and compiled `llama.cpp` KV snapshots ("knowledge shelves") with hybrid topic routing and FTO/patent exclusion.

Core `pyproject.toml` dependencies are unchanged.

## Modules

| Module | Purpose |
| --- | --- |
| [`search.py`](search.py) | Mixed JP/EN BM25 tokenization & scoring, pluggable embedding backend interface (optional local `ruri-v3-30m-lite` INT8 ONNX via `SHELF_EMBED_MODEL_DIR`), RRF fusion, hybrid strand scoring, and delegation gate (`extract_concept_ids` included). |
| [`select.py`](select.py) | Deterministic anchor selection (IDF/raw), 0–2 hop BFS subgraph expansion, `compact`/`full` concept card rendering, and strict token-budget excerpt packing with manifest accounting. |
| [`bake.py`](bake.py) | Assembles `persona + shared contract + knowledge excerpt` system prompts and compiles them into `llama.cpp` slot KV snapshots (`/v1/chat/completions` + `/slots/<slot>?action=save`). Always erases the slot in a `finally` block. |
| [`shelf.py`](shelf.py) | Manifest loading/saving/indexing, SHA-256 verification, judge-block stripping, and `restore_and_query()` (copies snapshot, restores slot, queries, erases slot, removes temp snapshot). |
| [`adapters/okf.py`](adapters/okf.py) | OKF Markdown KB reader (`<kb_root>/concepts/*.md` + optional `synonyms.json`). Excludes all FTO (Freedom-to-Operate) and Patent concepts by default (`exclude_fto=True`). |

## Hybrid Routing & Gate

Per-strand score and delegation gate:

```text
bm25_norm    = min(1.0, bm25_max / 10.0)
emb_norm     = clamp((emb_max - 0.70) / 0.25, 0.0, 1.0)
hybrid_score = 0.65 * bm25_norm + 0.35 * emb_norm

delegate = (bm25_max >= 2.0 OR emb_max >= 0.90) AND hybrid_score >= 0.35
```

Thresholds can be tuned via environment variables without editing code.

## Environment Variables

All paths, endpoints, and thresholds are configured via environment variables (no secrets or personal identifiers are embedded in code):

| Variable | Default | Description |
| --- | --- | --- |
| `SHELF_DIR` | unset | Directory containing compiled shelf snapshots, excerpts, and `manifest.json`. |
| `SHELF_MANIFEST_PATH` | `<SHELF_DIR>/manifest.json` | Optional explicit path to the shelf manifest JSON. |
| `SHELF_LLAMA_URL` | `http://127.0.0.1:8086` | `llama.cpp` server base URL used by `bake.py` and `shelf.py`. |
| `SHELF_SNAPSHOT_DIR` | `/snapshots` | Snapshot directory visible to `llama.cpp`. |
| `SHELF_CHAT_SLOT` | `0` | Slot index used for bake/restore/erase. |
| `SHELF_SNAPSHOT_MAX_BYTES` | `26214400` (25 MiB) | Size guard triggering one re-bake retry if a slot snapshot is bloated. |
| `SHELF_EMBED_MODEL_DIR` | unset | Optional local directory containing `ruri-v3-30m-lite` INT8 ONNX assets. |
| `SHELF_ROUTE_THRESHOLD` | `0.35` | Minimum `hybrid_score` required to delegate. |
| `SHELF_BM25_MIN_GATE` | `2.0` | Minimum `bm25_max` to pass the lexical gate. |
| `SHELF_EMB_OVERRIDE` | `0.90` | Minimum `emb_max` to pass the embedding override gate. |

## FTO / Patent Exclusion

`adapters/okf.py` excludes a concept by default when any of the following matches:

- Concept ID contains `fto`, or starts with `patent-` / `hea-patent-`.
- Frontmatter `type` is `patent` or `fto`.
- Frontmatter `tags` contains `fto` or `patent`.
- Frontmatter `title` or `description` contains the word `fto`.

Excluded concepts are omitted from both the loaded concept map and all link edges.

## Measurement Conditions

Representative compiled knowledge-shelf KV snapshot figures were measured under the following conditions:

- **Model:** Gemma 4 E4B (QAT Q4 GGUF)
- **Environment:** Local CPU
- **Excerpt length:** ~1200 tokens
- **Snapshot size:** ~20 MB
- **Restore time:** ~5 ms
- **Mechanism:** `llama.cpp` slot snapshot (`/slots/<slot>?action=save` and `restore`)

Actual snapshot sizes, bake times, and restore latencies vary with model architecture, quantization, hardware, and excerpt length.

## Testing

All tests are stdlib-only and perform no network, Discord, or Docker operations:

```bash
python3 -m unittest discover -s plugins/knowledge-shelf -p "test_*.py" -v
```
