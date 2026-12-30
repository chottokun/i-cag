# cag-memory-gateway (`i-cag`)

[![CI](https://github.com/chottokun/i-cag/actions/workflows/ci.yml/badge.svg)](https://github.com/chottokun/i-cag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

OpenAI API 互換（`/v1/chat/completions`, `/v1/models`, `stream: true` 対応）の個人向け会話ボットゲートウェイです。  
`llama-server`（`-np 2 --swa-full`）の前段に配置し、ユーザーごとの長期記憶管理（**Incremental CAG + ハイブリッド Dreaming + Cold RAG 蓄積**）を提供します。

---

## アーキテクチャ概要

```mermaid
flowchart LR
    Client["OpenAI互換クライアント<br/>(Open WebUI / SDK / curl)"]
    GW["cag-memory-gateway<br/>(FastAPI / MemoryEngine)"]
    DB[("SQLite (WAL)<br/>hot_memory / append_buffer<br/>cold_rag_archive / dream_logs<br/>correction_flags")]
    Snap[("KV Snapshots<br/>user_&lt;id&gt;_current.bin")]
    Slot0["llama-server Slot 0<br/>(CHAT_SLOT: 会話・KV復元/保存)"]
    Slot1["llama-server Slot 1<br/>(EXTRACT_SLOT: 事実抽出・Dreaming整理)"]

    Client -->|"POST /v1/chat/completions"| GW
    GW <-->|"会話・KVキャッシュ"| Slot0
    GW -->|"ユーザー発言のみ送信"| Slot1
    GW <-->|"記憶の読み書き・退避"| DB
    GW <-->|"save / restore"| Snap
    Slot0 <-->|"KVダンプ"| Snap
```

## 主な特徴

- **「参考にする」個人ボット設計**: 記憶を自然に踏まえつつ、記憶にない一般的な質問や雑談にもそのまま回答します。
- **自己汚染の構造的遮断**: 事実抽出には**ユーザー自身の発言のみ**を渡し、アシスタント応答（幻覚や復唱）の取り込みを防ぎます（Open WebUI のタイトル生成などのメタタスクも自動スキップ）。
- **`-np 2` スロット役割分離**: `chat_slot=0`（会話・KV スナップショット・Dreaming 後の pre-warm）と `extract_slot=1`（事実抽出・Dreaming LLM 整理）をクライアント層で強制分離します。
- **自己訂正ループ（末尾判定 + 抽出スロットバックストップ → 訂正フラグ）**: 非ストリーム応答の末尾判定に加え、抽出スロット（`extract_slot`）へターン開始前の有効状態とユーザー発言を渡して訂正・撤回を同時検出（`source="extract_backstop"`）します。末尾判定の欠落・破損やストリーミング経路でも訂正を取りこぼさず、同一ターン重複・衝突（先着の末尾判定を優先）と差分ゲートでフィルタしたうえで Dreaming 時の見直しフェーズで `hot_memory` へ反映します。末尾判定の契約文は最小化して実例を1件添え、最新のユーザーターンの末尾に出力形式メモを1行追加しています（履歴が伸びても区切りが欠落しにくくするため）。
- **ハイブリッド Dreaming + Cold RAG 蓄積**:
  - 会話中は `append_buffer` への追記のみで待ち時間を発生させません（`overflow_policy: "defer_to_idle_or_batch"` 時）。
  - アイドル検知（デフォルト 15 分）、夜間バッチ（`POST /admin/dream_all`）、または上限超過時の即時整理（`overflow_policy: "dream_now"`）で LLM による表記揺れ統合・矛盾削除・優先度剪定を実行します。統合指示文の KV キャッシュを prefix スナップショット（`dream_prefix_<hash>.bin`）として作り置きして再利用し、指示変更時はハッシュの変化で自動再生成します。
  - LLM 出力が構造的根拠なく既存の記憶を降格・消失させた場合は、降格プッシュバックガードが対象キーのみを復元して `demotion_blocked` を記録します。また、`append_buffer` と pending 訂正フラグが空かつ `max_hot_keys` 以内のときは統合をスキップ（`mode: "skipped_empty"`）し、不要な LLM 呼び出しや KV キャッシュ破棄を防ぎます（`POST /admin/dream_all` の `{"force": true}` 時を除く）。
  - LLM 出力が不正な場合でも決定論的フォールバックが動作し、`max_hot_keys` を超えた記憶は SQLite の `cold_rag_archive` へ退避蓄積されます。
- **SQLite (WAL モード) 永続化**: 異常終了に強く、将来の RAG 検索（FTS5 / ベクトル検索等）へ拡張しやすい構成です。

---

## クイックスタート（Docker Compose）

### 1. モデルの配置

`./models/` ディレクトリに GGUF モデル（[docker-compose.yml](docker-compose.yml) の既定値では `gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`）を配置します。

> [!NOTE]
> GPU を使わない CPU 環境の場合は、[docker-compose.yml](docker-compose.yml) の `llama-server` イメージを `ghcr.io/ggml-org/llama.cpp:server` に変更し、`deploy` セクションを外してください。

### 2. コンテナの起動

デフォルトでは fail-closed のため、`docker-compose.yml` の `cag-gateway.environment` に `CAG_API_KEY` を設定してから起動します（ローカル開発で無認証にする場合のみ `CAG_ALLOW_NO_AUTH: "1"` を明示指定してください）。

```bash
docker compose up -d --build
```

ヘルスチェック（認証不要）:

```bash
curl http://127.0.0.1:8090/health
```

### 3. OpenAI 互換 API として呼び出す

Open WebUI 等から接続する場合は、Base URL に `http://<host>:8090/v1`、API Key に設定した `CAG_API_KEY` を指定します。  
ユーザー識別には `X-User-Id` ヘッダー（優先）またはリクエストボディの `user` フィールドを使用します（未指定時は `default_user`）。  
複数人が参加するチャンネル共有記憶を使う場合は `X-Channel-Id`（および任意で URL エンコード可能な `X-Speaker-Name`）ヘッダーを付与します。

```bash
curl http://127.0.0.1:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <your-api-key>" \
  -H "X-User-Id: alice" \
  -d '{
    "model": "gemma-4-e4b-cag-bot",
    "messages": [{"role": "user", "content": "東京に住んでいます。"}]
  }'
```

---


### 人格プロンプトの注入（`system` / `developer`）

呼び出し側が送る `system` / `developer` メッセージは破棄せず、人格ヘッダとして先頭に配置し、直後にエンジン固定の「記憶の利用ルール＋記憶ブロック」を合成します。

1. **優先順位**: リクエスト内の `system` / `developer`（複数あれば連結） → 起動時にロードした `CAG_SYSTEM_PROMPT_FILE` → 組み込みデフォルト人格。
2. **境界ルール**: 記憶の扱いはエンジンの利用ルールが人格側より優先し、記憶ブロックの内容は人格・口調を上書きする指示としては解釈しません。
3. **運用上の注意**: リクエスト `system` が最優先のため、ゲートウェイ側で人格を強制固定したい用途には向きません（信頼できるクライアントからの利用を想定）。また、同一ユーザー内で人格を切り替えたターンは先頭プレフィックスが変わるため KV キャッシュが再計算されます。

## 設定リファレンス

設定は YAML ファイル（`CAG_CONFIG_PATH` でパス指定）および環境変数（`CAG_*`）で指定できます。環境変数が YAML より優先されます。サンプルは [config.example.yaml](config.example.yaml) を参照してください。

| 環境変数 | YAML キー | デフォルト値 | 説明 |
|---|---|---|---|
| `CAG_LLAMA_URL` | `llama_url` | `http://127.0.0.1:8086` | `llama-server` の URL |
| `CAG_MODEL_ID` | `model_id` | `gemma-4-e4b-cag-bot` | `/v1/models` 等で返すモデル ID |
| `CAG_API_KEY` | `api_key` | `null` | `Authorization: Bearer <key>` 用の API キー（未設定かつ `CAG_ALLOW_NO_AUTH` が無効な場合は起動拒否 / fail-closed） |
| `CAG_ALLOW_NO_AUTH` | `allow_no_auth` | `false` | `CAG_API_KEY` 未設定時の無認証アクセスを明示的に許可するローカル開発用オプトイン（`1`/`true`） |
| `CAG_SYSTEM_PROMPT_FILE` | `system_prompt_file` | `null` | 起動時に1回読み込むデフォルト人格ファイル（`system` 未送信時に使用） |
| `CAG_STATE_TEMPLATE` | `state_template` | `null` | ターン毎に最新ユーザー発言末尾へ注入する状態テンプレート（`{{date}}` / `{{time}}` / `{{weekday}}`、未設定時は注入なし） |
| `CAG_STATE_TEMPLATE_FILE` | `state_template_file` | `null` | 状態テンプレートファイルのパス（`CAG_STATE_TEMPLATE` が非空の場合はそちらを優先） |
| `CAG_DATA_DIR` | `data_dir` | `./data` | SQLite DB (`cag_memory.db`) の格納先 |
| `CAG_SNAPSHOT_DIR` | `snapshot_dir` | `./data/snapshots` | KV スナップショットの格納先（`llama-server` と共有） |
| `CAG_CHAT_SLOT` | `chat_slot` | `0` | 会話用スロット番号（`extract_slot` と重複不可） |
| `CAG_EXTRACT_SLOT` | `extract_slot` | `1` | 抽出・整理用スロット番号 |
| `CAG_MAX_HOT_KEYS` | `max_hot_keys` | `30` | ホット記憶（`hot_base`）の最大キー数 |
| `CAG_MAX_BUFFER_ITEMS` | `max_buffer_items` | `10` | 追記バッファ（`append_buffer`）の上限件数 |
| `CAG_IDLE_DREAM_SEC` | `idle_dream_sec` | `900.0` | 会話停止後に自動 Dreaming する秒数（`0` で無効） |
| `CAG_OVERFLOW_POLICY` | `overflow_policy` | `defer_to_idle_or_batch` | `defer_to_idle_or_batch` または `dream_now` |
| `CAG_HISTORY_CHECKPOINT_TURNS` | `history_checkpoint_turns` | `0` | `0` は履歴そのまま、`N > 0` は N ターン単位で窓切り |
| `CAG_REQUEST_TIMEOUT_SEC` | `request_timeout_sec` | `120.0` | `llama-server` へのリクエストタイムアウト秒数 |
| `CAG_DREAM_TIMEOUT_SEC` | `dream_timeout_sec` | `300.0` | Dreaming 統合・prefix 構築専用のタイムアウト秒数 |
| `CAG_DREAM_THINKING` | `dream_thinking` | `true` | Dreaming 統合でモデルの思考 (thinking) を有効化。保持精度が上がる代わりに統合が長くなる。CPU 環境等で既定（`300.0` 秒）を超える場合は、専用の `CAG_DREAM_TIMEOUT_SEC` の引き上げ（例: `600`）を推奨 |
| `CAG_DOC_SNAPSHOT_BUDGET_BYTES` | `doc_snapshot_budget_bytes` | `1073741824` | KV Knowledge Swap 用ドキュメントスナップショットの総容量上限（バイト） |
| `CAG_DOC_PREFILL_TIMEOUT_SEC` | `doc_prefill_timeout_sec` | `300.0` | 知識ドキュメントの事前 prefill タイムアウト秒数 |
| `CAG_MIX_USER_MEMORY_IN_CHANNEL` | `mix_user_memory_in_channel` | `false` | `X-Channel-Id` 指定時に話者本人の個人記憶もプロンプトへ混在させるか |
| `CAG_ENABLE_BASE_PREFIX_CACHE` | `enable_base_prefix_cache` | `true` | 不変プレフィックス（人格＋契約ブロック）の KV スナップショット遅延キャッシュを有効化 |

サーバー待受設定（CLI 起動時）: `CAG_HOST`（既定 `0.0.0.0`）、`CAG_PORT`（既定 `8090`）

---

## エンドポイント一覧

デフォルトでは fail-closed で動作し、`CAG_API_KEY` が未設定（または空・空白のみ）かつ `CAG_ALLOW_NO_AUTH=1`（`allow_no_auth: true`）が明示されていない場合は起動を拒否します。`CAG_API_KEY` が設定されている場合、`/health` 以外のすべてのエンドポイントに `Authorization: Bearer <api_key>` が必要です。

### OpenAI 互換 API

- `GET /v1/models` — 利用可能モデル一覧の取得
- `POST /v1/chat/completions` — 会話生成（`stream: true` による SSE ストリーミング対応）。非ストリーム応答には末尾判定結果 `x_cag_judgment` と記憶更新メタ `x_cag_meta`（`backstop_corrections` / `backstop_flags_recorded` / `backstop_flags_dropped` を含む）が付き、ストリーム応答には末尾判定は含まれません（バックストップ抽出はバックグラウンドで実行されます）

### 管理・運用 API

- `GET /health` — ゲートウェイおよび `llama-server` の稼働状態確認（認証不要）
- `GET /admin/memory/{user_id}` — `hot_base` / `buffer` / `cold_rag` の参照
- `GET /admin/memory/{user_id}/cold_rag.jsonl` — Cold RAG 蓄積データの JSONL エクスポート
- `POST /admin/dream/{user_id}` — 指定ユーザーの即時 Dreaming 実行
- `POST /admin/dream_all` — 未整理ユーザーの一括 Dreaming 実行（`{"force": true}` で全ユーザー対象）
- `GET /admin/dream_log?limit=50` — Dreaming 実行履歴ログの取得（`limit` は `1`〜`500`）
- `POST /admin/config` — `overflow_policy` / `idle_dream_sec` / `max_hot_keys` / `max_buffer_items` / `mix_user_memory_in_channel` の動的変更
- `GET /admin/channels` — チャンネル共有記憶の一覧取得
- `GET /admin/channels/{channel_id}/memory` — 指定チャンネルの `hot_base` / `buffer` / `cold_rag` / `pending_flags` 参照
- `GET /admin/channels/{channel_id}/cold_rag.jsonl` — 指定チャンネルの Cold RAG JSONL エクスポート
- `POST /admin/channels/{channel_id}/dream` — 指定チャンネルの即時 Dreaming 実行
- `POST /admin/docs` / `PUT /admin/docs/{doc_id}` / `GET /admin/docs` / `GET /admin/docs/{doc_id}` / `DELETE /admin/docs/{doc_id}` — KV Knowledge Swap 用ドキュメントの登録・更新・参照・削除
- `PUT /admin/mounts/{user_id}` / `GET /admin/mounts` / `GET /admin/mounts/{user_id}` / `DELETE /admin/mounts/{user_id}` — ユーザーごとの知識ドキュメントマウント管理

---

## ローカル開発・テスト（uv）

Python 3.12 以上が必要です（標準ターゲットおよびコンテナ環境は Python 3.14）。パッケージ・仮想環境管理には [uv](https://docs.astral.sh/uv/) を使用しています（`uv.lock` をコミット済み）。

```bash
# 1. 仮想環境の構築と開発用依存のインストール
uv sync

# 2. テスト・カバレッジ（警告はエラー扱い、カバレッジ85%未満で失敗）
uv run pytest -v --cov

# 3. Lint・フォーマット・型チェック
uv run ruff check .
uv run ruff format .
uv run mypy src

# 4. ローカル起動（別途 llama-server が起動している状態で）
CAG_LLAMA_URL=http://127.0.0.1:8086 CAG_API_KEY=dev-secret uv run cag-gateway
# ローカル開発で無認証にする場合のみ:
# CAG_LLAMA_URL=http://127.0.0.1:8086 CAG_ALLOW_NO_AUTH=1 uv run cag-gateway
# uvicorn を直接起動する場合（factory モード）:
# CAG_LLAMA_URL=http://127.0.0.1:8086 CAG_API_KEY=dev-secret uv run uvicorn cag_gateway.main:create_app --factory --host 0.0.0.0 --port 8090
```

依存の追加・更新は `uv add <pkg>` / `uv add --dev <pkg>` / `uv lock --upgrade` で行います。

---

## プロジェクト構成

```text
.
├── .github/workflows/ci.yml   # CI (Python 3.12-3.14 ruff/mypy/pytest + Docker build)
├── Dockerfile                 # python:3.14-slim + uv ベースのコンテナ定義
├── docker-compose.yml         # llama-server + cag-gateway 構成
├── config.example.yaml        # 設定ファイルサンプル
├── pyproject.toml             # プロジェクト・ruff・mypy・pytest 設定
├── docs/
│   └── compiled-prefix-persona-demo.md  # 事前コンパイル KV スナップショット検証記録
├── src/cag_gateway/
│   ├── config.py              # 設定ロード・バリデーション
│   ├── knowledge.py           # KV Knowledge Swap テンプレート・ID/予算バリデーション
│   ├── llama_client.py        # スロット分離強制 HTTP クライアント
│   ├── main.py                # FastAPI アプリファクトリ・エンドポイント
│   ├── memory.py              # 事実抽出・Dreaming 整理・会話制御エンジン
│   ├── prompts.py             # プロンプト定数・状態テンプレート展開
│   ├── scheduler.py           # アイドルタイマー・夜間バッチスケジューラ
│   └── store.py               # SQLite (WAL) 永続化ストア
└── tests/                     # 単体・結合テスト群
```

## 参考・謝辞（References / Acknowledgements）

- [llama.cpp](https://github.com/ggml-org/llama.cpp)（MIT License）— `--swa-full`、KV キャッシュ量子化、`/slots/{id}?action=save|restore` による状態永続化バックエンド
- [unsloth/gemma-4-E4B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-E4B-it-qat-GGUF)（Apache 2.0 License）— 既定の動作確認モデル
- [Brian J. Chan et al. (2024) Don't Do RAG: When Cache-Augmented Generation is All You Need for Knowledge Tasks](https://arxiv.org/abs/2412.15605) — CAG（Cache-Augmented Generation）の着想元
- [Zhiyu Li et al. (2026) MemT-1.0: Towards Memory-Native Evolution](https://arxiv.org/abs/2610.26825) — 重みの外側に記憶状態を持つ設計の着想元
- 検証記事・再現用ノートブック: [Incremental CAG と Dreaming の実証ブログ](https://bwgift.hatenadiary.jp/entry/2026/11/30/224849) / [Colab 再現ノート（Gist）](https://gist.github.com/chottokun/a768d1374f8c20564fa24e60373d187e) / [事前コンパイル KV スナップショット検証記録](docs/compiled-prefix-persona-demo.md)

## ライセンス

[MIT License](LICENSE)

> [!NOTE]
> MIT License は本リポジトリに含まれるソースコードおよび設定ファイルにのみ適用されます。実行時に別途取得するモデル（例: [Gemma 4](https://huggingface.co/unsloth/gemma-4-E4B-it-qat-GGUF) は Apache 2.0 License）や推論バックエンド（[llama.cpp](https://github.com/ggml-org/llama.cpp) は MIT License）には、それぞれのライセンスが適用されます。本リポジトリにはモデルの重みファイルや推論バイナリは同梱していません。
