# Knowledge Shelf Plugin for i-cag

Optional, stdlib-first modules for turning structured knowledge bases into budgeted excerpts and compiled `llama.cpp` KV snapshots ("knowledge shelves") with hybrid topic routing and FTO/patent exclusion.

Core `pyproject.toml` dependencies are unchanged.

## Modules

| Module | Purpose |
| --- | --- |
| [`search.py`](search.py) | Mixed JP/EN BM25 tokenization & scoring, pluggable embedding backend interface (optional local `ruri-v3-30m-lite` INT8 ONNX via `SHELF_EMBED_MODEL_DIR`), RRF fusion, hybrid strand scoring, and delegation gate (`extract_concept_ids` included). |
| [`select.py`](select.py) | Deterministic anchor selection (IDF/raw), 0–2 hop BFS subgraph expansion, `compact`/`full` concept card rendering, and strict token-budget excerpt packing with manifest accounting. |
| [`bake.py`](bake.py) | Assembles `persona + shared contract + knowledge excerpt` system prompts and compiles them into `llama.cpp` slot KV snapshots (`/v1/chat/completions` + `/slots/<slot>?action=save`). Always erases the slot in a `finally` block. |
| [`shelf.py`](shelf.py) | Manifest loading/saving/indexing, path containment checks, stat-cached SHA-256 verification, 4-stage atomic snapshot staging (`direct`/`hardlink`/`cached_copy`/`ephemeral`), optional dedicated-slot reuse, staged snapshot GC, judge-block stripping, and `restore_and_query()`. |
| [`adapters/okf.py`](adapters/okf.py) | OKF Markdown KB reader (`<kb_root>/concepts/*.md` + optional `synonyms.json`). Excludes all FTO (Freedom-to-Operate) and Patent concepts by default (`exclude_fto=True`). |

## Snapshot Staging, Hash Cache, GC, and Dedicated Slots

`shelf.restore_and_query()` uses `stage_snapshot()` with four modes (`staging_mode`):

| Mode | Behavior | Reuse I/O |
| --- | --- | --- |
| `auto` (default) | Uses `direct` when `snap_src.parent == snapshot_dir`, otherwise `hardlink` falling back to `cached_copy` on `EXDEV`/`EPERM`/`EACCES`/`EOPNOTSUPP`/`ENOTSUP`/`EMLINK`. | 0 B |
| `direct` | Requires `snap_src.parent == snapshot_dir` (raises `ValueError` otherwise); passes original filename to `llama.cpp`. | 0 B |
| `persistent` | Always stages as `shelf_staged_<token>_<version_tag>.bin` using `hardlink` → `cached_copy` fallback. | 0 B |
| `ephemeral` | Legacy copy-and-delete mode using a PID/thread/nonce-unique filename deleted in `finally`. | full copy |

- **Streaming & stat-cached SHA-256**: `bake.sha256_file()` uses `hashlib.file_digest()`, and `verify_snapshot_hash()` caches digests in a bounded thread-safe LRU dict (256 entries) keyed by `(resolved_path, st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns)`. Hashing runs outside the cache lock.
- **Path containment**: both `item["snapshot_file"]` and `item["excerpt_file"]` must be relative paths resolving inside `shelf_dir` (absolute paths, `..`, and external symlinks raise `ValueError`).
- **Staged file naming & POSIX safety**: `version_tag` uses the first 16 hex chars of `snapshot_sha256` when provided, or a SHA-256 over resolved path + `stat` metadata (avoiding collisions for Japanese-only topics). Copies use `shutil.copyfile()` so `mtime` reflects copy time for true LRU eviction, and hardlinks never call `os.utime()`. Every `os.replace()` cleans up its `.tmp` in `finally` to avoid POSIX same-inode hardlink leftovers.
- **Return fields**: preserves all 13 original keys and adds `stage_mode`, `stage_ms`, `stage_reused`, and `restore_skipped`. With default `staging_mode="auto"`, staged files persist so `temp_snap_deleted` is `False` (it is `True` only in `ephemeral` mode). `total_s` includes `stage_ms / 1000 + restore_s + gen_s`.
- **GC helpers**: `collect_staged_snapshot_names(items)` computes active `shelf_staged_*.bin` filenames across manifests; `prune_staged_snapshots(snapshot_dir, keep_names, max_bytes=..., orphan_tmp_max_age_s=3600.0)` removes only obsolete `shelf_staged_*.bin` and aged `.shelf_staged_*.tmp` files (never touching `user_*`, `chctx_*`, `doc_*`, `base_prefix_*`, `dream_prefix_*`, `shelf_*.bin`, or `lore_bot_*`). `max_bytes` LRU eviction applies only to standalone `cached_copy` files (`st_nlink == 1`), never hardlinks.
- **Dedicated-slot reuse (`erase_after=False, skip_restore_if_loaded=True`)**:
  - `skip_restore_if_loaded=True` with `erase_after=True` raises `ValueError`.
  - In-process slot tracking stores `(filename, version_tag, st_dev, st_ino, st_size, st_mtime_ns)` per `(llama_url, slot)` and is serialized with a per-slot `threading.Lock`, preventing false skips after in-place `direct` re-bakes and clearing on errors or `erase`.
  - **Operational warning**: the default [`docker-compose.yml`](../../docker-compose.yml) runs `-np 2` with `CAG_CHAT_SLOT=0` and `CAG_EXTRACT_SLOT=1` (also `!deep`'s default slot), so **both `slot=0` and `slot=1` are shared**. Only enable `erase_after=False, skip_restore_if_loaded=True` when running a dedicated shelf slot (for example, `-np 3` with `-c` scaled proportionally, `--swa-full` enabled, and `slot=2` owned exclusively by a single process).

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
