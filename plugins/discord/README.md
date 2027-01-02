# Discord Bridges for i-cag

Optional Discord bot bridges for connecting an **i-cag** gateway to Discord without adding Discord dependencies to core `pyproject.toml`.

- **`sara_bot.py`** — conversational chat bridge backed by the live OpenAI-compatible i-cag HTTP endpoint (`/v1/chat/completions`).
- **`lore_bot.py`** — librarian bridge backed by compiled knowledge-shelf KV snapshots and a pluggable topic-scoring module.

## Architecture

```
Discord Server
  ├── Sara Bot (sara_bot.py)
  │     • Mention-only by default (SARA_MENTION_ONLY=1)
  │     • Ignores Lore-only mentions so both bots never talk over each other
  │     • Records Lore's messages into channel history for shared context
  │     • Serializes turns with an asyncio.Lock queue lock
  │     • Calls i-cag gateway /v1/chat/completions (default timeout 180s)
  │
  └── Lore Bot (lore_bot.py)
        • Responds when mentioned, or always-on in optional LORE_CHANNEL_ID
        • Runs topic scoring via LORE_DELEGATE_SCRIPT against LORE_SHELF_DIR
        • Restores the matched shelf snapshot into LORE_GATEWAY_CONTAINER
        • Queries the librarian persona, erases slot 0, and deletes temp snapshot
        • Serializes turns with threading.Lock + fcntl.flock slot lock
```

Both bots enforce a single running instance via pidfiles and redact secrets from log output.

## Discord Developer Portal Setup

1. Create two bot applications (one for Sara, one for Lore) in the [Discord Developer Portal](https://discord.com/developers/applications).
2. Under **Bot → Privileged Gateway Intents**, enable:
   - **Message Content Intent** (required so the bots can read message text and detect mentions/commands).
3. Generate an invite URL under **OAuth2 → URL Generator**:
   - Scopes: `bot`
   - Permissions integer: **`85056`** (includes reading messages/history and sending messages/embeds cleanly without administrator rights).
4. Copy each bot token into a local secret file (recommended permissions `600`), never committing tokens to git.

## Installation

Install the optional dependencies into a dedicated virtual environment (they are intentionally excluded from core `i-cag` dependencies):

```bash
python3 -m venv .venv-discord
. .venv-discord/bin/activate
pip install -r plugins/discord/requirements.txt
```

## Environment Variables

All IDs, paths, and endpoints are configured via environment variables. Placeholders below must be replaced with your own values.

### `sara_bot.py`

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `SARA_BOT_TOKEN` | Yes* | — | Bot token override (prefer `SARA_BOT_TOKEN_FILE`). |
| `SARA_BOT_TOKEN_FILE` | Yes* | `~/.secrets/sara-bot/token.txt` | Path to file containing the Discord bot token. |
| `ICAG_API_KEY` | No | — | Optional gateway API key override (omit when gateway `CAG_API_KEY` is unset; prefer `ICAG_API_KEY_FILE`). |
| `ICAG_API_KEY_FILE` | No | `~/.secrets/i-cag/api-key.txt` | Optional path to file containing the i-cag API key. |
| `SARA_CHANNEL_IDS` | Yes | `""` | Comma-separated Discord channel IDs (e.g. `111111111111111111,222222222222222222`). |
| `ICAG_API_URL` | No | `http://localhost:8090/v1/chat/completions` | i-cag gateway chat completions URL. |
| `ICAG_MODEL` | No | `gemma-4-e4b-cag-bot` | Model name sent to the gateway. |
| `SARA_MENTION_ONLY` | No | `1` | Require mentioning Sara before replying (`1` or `0`). |
| `SARA_THREAD_SUPPORT` | No | `0` | Opt in to threads under allowed channels: join new threads, keep per-thread history, and reply there only when mentioned or replied to (`1` or `0`). |
| `SARA_REPLY_TRIGGER` | No | `0` | Treat a reply to one of Sara's messages as a mention-equivalent trigger in allowed channels (`1` or `0`). |
| `SARA_LORE_BOT_ID` | No | unset | Optional Lore bot user ID; Sara records its posts into history and stays silent on Lore-only mentions. |
| `SARA_ALLOWED_BOT_IDS` | No | `""` | Optional comma-separated peer bot IDs allowed to trigger Sara. |
| `SARA_EXPECTED_CLIENT_ID` | No | unset | Optional client ID check logged at startup. |
| `SARA_HISTORY_TURNS` | No | `6` | Number of user/assistant turn pairs kept per channel. |
| `SARA_MAX_TOKENS` | No | `200` | Maximum completion tokens requested from i-cag. |
| `SARA_REQUEST_TIMEOUT_SECONDS` | No | `180` | HTTP timeout for gateway requests. |
| `SARA_PID_FILE` | No | `./sara_bot.pid` | Path to the single-instance pidfile. |
| `SARA_DOCKER_CONTAINER` | No | unset | Optional container name to re-exec into if `discord.py`/`aiohttp` are not installed on the host. |
| `SARA_DOCKER_PYTHON` | No | `python3` | Python executable path inside `SARA_DOCKER_CONTAINER`. |

\*Provide either the direct env var or the corresponding secret file.

### `lore_bot.py`

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `LORE_BOT_TOKEN` | Yes* | — | Bot token override (prefer `LORE_BOT_TOKEN_FILE`). |
| `LORE_BOT_TOKEN_FILE` | Yes* | `~/.secrets/librarian-bot/token.txt` | Path to file containing the Discord bot token. |
| `LORE_DELEGATE_SCRIPT` | Yes | unset | Path to the Python module implementing `score_utterances`, `extract_concept_ids`, and `LIBRARIAN_INNER_SCRIPT`. |
| `LORE_SHELF_DIR` | Yes | unset | Directory containing compiled knowledge shelf snapshots, excerpts, and `manifest.json`. |
| `LORE_MANIFEST_PATH` | No | `<LORE_SHELF_DIR>/manifest.json` | Optional explicit path to the shelf manifest JSON. |
| `LORE_PERSONA_FILE` | No | `plugins/discord/persona-librarian.txt` | Path to the librarian persona prompt file. |
| `LORE_CHANNEL_ID` | No | unset | Optional dedicated channel ID where Lore replies without requiring a mention. |
| `LORE_ALLOWED_BOT_IDS` | No | `""` | Optional comma-separated peer bot IDs allowed to trigger Lore. |
| `LORE_GATEWAY_CONTAINER` | No | `cag-memory-gateway` | Container name hosting the i-cag gateway and KV snapshot directory. |
| `LORE_GATEWAY_SNAPSHOT_DIR` | No | `/snapshots` | Snapshot directory path inside `LORE_GATEWAY_CONTAINER`. |
| `LORE_LLAMA_URL` | No | unset | Optional `llama-server` URL to call `plugins/knowledge-shelf/shelf.py` directly (bypasses `docker cp`/`exec` when paired with `LORE_SNAPSHOT_DIR`). |
| `LORE_SNAPSHOT_DIR` | No | unset | Optional host-accessible path to `llama-server`'s `--slot-save-path` directory; enables direct `restore_and_query()` mode when paired with `LORE_LLAMA_URL`. |
| `LORE_CONTRACT_FILE` | No | unset | Optional shared contract prompt file for direct mode (falls back to delegate module's `SHARED_CONTRACT` if defined, else empty). |
| `LORE_STAGING_MODE` | No | `auto` | Staging mode for direct mode: `auto`, `direct`, `persistent`, or `ephemeral`. |
| `LORE_SHELF_SLOT` | No | `0` | Inference slot for direct shelf queries (`0` acquires the shared `flock`; non-zero skips `cag-slot0-turn.lock`). |
| `LORE_SHELF_DEDICATED_SLOT` | No | `0` | Opt-in dedicated-slot reuse (`erase_after=False, skip_restore_if_loaded=True`). Rejected when `LORE_SHELF_SLOT=0`. |
| `LORE_SLOT_LOCK_FILE` | No | `/tmp/cag-slot0-turn.lock` | Cross-process `flock` file used to serialize KV-slot 0 access. |
| `LORE_MAX_TOKENS` | No | `220` | Maximum completion tokens generated by the librarian. |
| `LORE_REQUEST_TIMEOUT_SECONDS` | No | `180` | Timeout waiting for a librarian response. |
| `LORE_PID_FILE` | No | `./lore_bot.pid` | Path to the single-instance pidfile. |
| `LORE_DOCKER_CONTAINER` | No | unset | Optional container name used to run a lightweight Discord IPC worker when `discord.py` is absent on the host. |
| `LORE_DOCKER_PYTHON` | No | `python3` | Python executable path inside `LORE_DOCKER_CONTAINER`. |
| `LORE_DEEP_KB_ROOT` | No | unset | Optional OKF-KB root directory enabling opt-in `!deep` / `/deep` / `!調査` multi-step ReACT mode via `plugins/react-agent` (falls back to `REACT_KB_ROOT`). |
| `LORE_DEEP_LLAMA_URL` | No | `http://127.0.0.1:8086` | `llama-server` base URL for `!deep` mode (falls back to `REACT_LLAMA_URL`). |
| `LORE_DEEP_LLAMA_SLOT` | No | `1` | Inference slot for `!deep` mode (`1` keeps `chat_slot=0` untouched; `0` acquires the shared `flock`). |
| `LORE_DEEP_MAX_STEPS` | No | `4` | Maximum ReACT reasoning steps per `!deep` query. |
| `LORE_DEEP_ENABLE_THINKING` | No | `0` | Enable model thinking mode (`enable_thinking=true`) during `!deep` runs. |
| `LORE_DEEP_DEBUG` | No | `0` | Always show debug diagnostics (`ms`, tokens, raw JSON, observations) during `!deep` runs (`!deep --debug <質問>` overrides per turn). |
| `LORE_DEEP_POST_PER_STEP` | No | `0` | `0` updates one progress message in place via `edit`; `1` posts each step as a separate message. |
| `LORE_DEEP_TRACE_FILE` | No | unset | Optional JSONL file path to append `StepEvent` traces for `!deep` runs. |
| `LORE_WAIT_SWITCH` | No | `1` | Enable deterministic 4-trigger Wait Switch on compiled shelf turns (`1` or `0`). When triggered, Lore bypasses the snapshot and escalates to `LORE_DEEP_KB_ROOT` (or returns `thinking_required` if unconfigured). |
| `LORE_SHELF_TTL_SECONDS` | No | unset | Optional maximum age (seconds) for compiled shelf `baked_at` timestamps; expired or undated snapshots trigger Wait Switch escalation and are rejected before restoring. |
| `LORE_EXPECTED_KB_VERSION` | No | unset | Optional expected KB version string (`kb_version` or `snapshot_sha256`); mismatched snapshots trigger Wait Switch escalation and are rejected before restoring. |
| `LORE_FAILURES_FILE` | No | unset | Optional `failures.jsonl` path used by `LoreEngine.record_failure()` for append-only failure logging (`miss\|stale\|use\|trigger\|drift`). |
| `LORE_EXTRA_MANIFEST_PATHS` | No | unset | Optional `os.pathsep`-separated extra shelf manifest paths; their items are merged into the topic index with per-item shelf dirs. |
| `LORE_KB_SPECS_FILE` | No | unset | Optional JSON list `[{kb, kb_dir, embed_cache}]` enabling multi-KB topic scoring (requires `LORE_EXTRACT_PY` + `LORE_EMBED_PYTHON`). |
| `LORE_EXTRACT_PY` | No | unset | Concept-extraction module used by the multi-KB scorer subprocess. |
| `LORE_EMBED_PYTHON` | No | unset | Python interpreter (with embedding deps) for the multi-KB scorer subprocess. |
| `LORE_QA_LOG_FILE` | No | unset | Optional append-only QA log JSONL (question/route/kb/topic/citations/latency; no usernames or user IDs). |
| `LORE_DEEP_LLAMA_CONTAINER` | No | unset | When set and `LORE_DEEP_LLAMA_URL` is unset, discover the deep llama-server IP via `docker inspect`. |
| `LORE_DEEP_LLAMA_PORT` | No | `8086` | Port used with `LORE_DEEP_LLAMA_CONTAINER` discovery. |

> **Dedicated shelf slot note**: Default `docker-compose.yml` configures `-np 2 -c 8192` (`CAG_CHAT_SLOT=0`, `CAG_EXTRACT_SLOT=1`, and `!deep` also defaults to `slot=1`). To enable `LORE_SHELF_DEDICATED_SLOT=1` safely without colliding with chat, extraction, Dreaming, or `!deep` ReACT, run `llama-server` with `-np 3` (scaling `-c`, e.g., `-c 12288`, with `--swa-full` enabled) and assign `LORE_SHELF_SLOT=2` exclusively to Lore.

#### Opt-in Multi-Step Research (`!deep`)

When `LORE_DEEP_KB_ROOT` is configured, prefixing a message to Lore with `!deep`, `/deep`, or `!調査` runs the multi-step ReACT agent (`plugins/react-agent`) and streams each reasoning step live to Discord:

- `!deep KVキャッシュとPrefix Cacheの関係は？` — live edit-in-place progress (default)
- `!deep --debug KVキャッシュの仕組み` — includes per-step latency, token counts, raw JSON preview, and observations
- Normal messages without the prefix keep the unchanged fast single-shelf snapshot path.

## Running

### Sara

```bash
export SARA_BOT_TOKEN_FILE=/path/to/sara-token.txt
export ICAG_API_KEY_FILE=/path/to/icag-api-key.txt
export SARA_CHANNEL_IDS=111111111111111111,222222222222222222
export SARA_LORE_BOT_ID=333333333333333333
export ICAG_API_URL=http://localhost:8090/v1/chat/completions
python3 plugins/discord/sara_bot.py
```

### Lore

```bash
export LORE_BOT_TOKEN_FILE=/path/to/lore-token.txt
export LORE_DELEGATE_SCRIPT=/path/to/delegate.py
export LORE_SHELF_DIR=/path/to/compiled-shelf
export LORE_PERSONA_FILE=/path/to/persona-librarian.txt
export LORE_CHANNEL_ID=444444444444444444
python3 plugins/discord/lore_bot.py
```

## Measurement Conditions

Representative compiled knowledge-shelf KV snapshot figures (about 20 MB snapshot size, about 5 ms restore time) were measured under the following conditions:

- **Model:** Gemma 4 E4B (QAT Q4 GGUF)
- **Environment:** Local CPU environment
- **Excerpt length:** About 1200 tokens
- **Mechanism:** `llama.cpp` slot snapshot

Actual snapshot sizes and restore latencies will vary depending on model architecture, quantization, hardware, and excerpt length.

## Testing Helpers

Pure routing and formatting helpers have zero Discord or network dependencies and can be tested with the standard library:

```bash
python3 -m unittest discover -s plugins/discord -p "test_*.py" -v
```
