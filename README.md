# cag-memory-gateway

OpenAI API 互換（`/v1/chat/completions`, `/v1/models`, `stream: true` 対応）の個人向け会話ボットゲートウェイです。`llama-server`（`-np 2 --swa-full`）の前段に配置し、ユーザーごとの記憶管理（Incremental CAG + ハイブリッド Dreaming + Cold RAG 蓄積）を提供します。

## 主な特徴

- **「参考にする」個人ボット設計**: 記憶を自然に踏まえつつ、一般的な質問や雑談にもそのまま回答します。
- **自己汚染の遮断**: 事実抽出にはユーザー自身の発言のみを渡し、アシスタント応答（幻覚や復唱）の取り込みを構造的に防ぎます。
- **`-np 2` スロット役割分離**: `CHAT_SLOT=0`（会話・KV スナップショット・Dreaming pre-warm）と `EXTRACT_SLOT=1`（事実抽出・Dreaming LLM 整理）をラッパーで強制分離します。
- **ハイブリッド Dreaming + Cold RAG 蓄積**:
  - 会話中は `append_buffer` への純粋追記のみ（待ち時間ゼロ）。
  - アイドル検知（デフォルト 15 分）または夜間バッチ（`POST /admin/dream_all`）、あるいは `overflow_policy: "dream_now"` 時に LLM で表記揺れ統合・矛盾削除・重要度剪定を実行し、溢れた低優先度記憶を SQLite の `cold_rag_archive` へ退避蓄積します。
- **SQLite (WAL モード) 永続化**: 異常終了に強く、将来的な RAG 検索（FTS5 / ベクトル列）への拡張が容易です。

## クイックスタート（Docker Compose）

1. `./models/` ディレクトリに GGUF モデル（例: `gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`）を配置します。
2. 起動します:

```bash
docker compose up -d --build
```

3. OpenAI 互換 API として呼び出します（Open WebUI 等からは Base URL に `http://<host>:8090/v1` を指定）:

```bash
curl http://127.0.0.1:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma-4-e4b-cag-bot",
    "user": "alice",
    "messages": [{"role": "user", "content": "松江市に住んでいます。"}]
  }'
```

## ローカル実行・テスト

```bash
pip install -e ".[dev]"
pytest -v
CAG_LLAMA_URL=http://127.0.0.1:8086 cag-gateway
```

## 管理エンドポイント

- `GET /health` — ゲートウェイおよび `llama-server` の稼働状態確認
- `GET /admin/memory/{user_id}` — `hot_base` / `buffer` / `cold_rag` の参照
- `GET /admin/memory/{user_id}/cold_rag.jsonl` — Cold RAG 蓄積データの JSONL エクスポート
- `POST /admin/dream/{user_id}` — 指定ユーザーの即時 Dreaming 実行
- `POST /admin/dream_all` — 未整理ユーザーの一括 Dreaming 実行（Cron 夜間バッチ向け）
- `GET /admin/dream_log` — Dreaming 実行履歴ログ
- `POST /admin/config` — `overflow_policy` / `idle_dream_sec` / `max_hot_keys` の動的変更
