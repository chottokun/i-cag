from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from cag_gateway.main import create_app
from cag_gateway.memory import EXTRACT_MAX_TOKENS, EXTRACTOR_PROMPT
from tests.fakes import FakeLlamaSlotClient, make_config


def test_slot_separation_and_user_only_extraction(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, idle_dream_sec=0.0)
    fake = FakeLlamaSlotClient(cfg.snapshot_dir)
    app = create_app(config=cfg, llama_client=fake)

    with TestClient(app) as client:
        r1 = client.post(
            "/v1/chat/completions",
            json={
                "model": cfg.model_id,
                "user": "alice",
                "messages": [{"role": "user", "content": "東京に住んでいて、職業は組み込みエンジニアです。"}],
            },
        )
        assert r1.status_code == 200
        body = r1.json()
        assert body["x_cag_meta"]["chat_slot"] == 0
        assert body["x_cag_meta"]["extract_slot"] == 1
        assert len(body["x_cag_meta"]["extracted_facts"]) == 2
        assert body["x_cag_meta"]["backstop_corrections"] == []
        assert body["x_cag_meta"]["backstop_flags_recorded"] == 0
        assert body["x_cag_meta"]["backstop_flags_dropped"] == []
        assert body["x_cag_meta"]["dream_triggered"] is None

        # Verify strict slot assignment & that assistant reply was NEVER passed to extractor
        chat_calls = [c for c in fake.calls if "JSON抽出器" not in c["messages"][0]["content"]]
        ext_calls = [c for c in fake.calls if "JSON抽出器" in c["messages"][0]["content"]]
        assert all(c["slot"] == 0 and c["cache_prompt"] is True for c in chat_calls)
        assert all(c["slot"] == 1 and c["cache_prompt"] is True and c["max_tokens"] == EXTRACT_MAX_TOKENS for c in ext_calls)
        assert ext_calls[0]["messages"][0]["content"] == EXTRACTOR_PROMPT
        assert "現在の記憶:" in ext_calls[0]["messages"][-1]["content"]
        assert "アシスタント応答" not in ext_calls[0]["messages"][-1]["content"]


def test_idle_dreaming_consolidation_and_cold_rag_export(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, idle_dream_sec=0.1, overflow_policy="defer_to_idle_or_batch")
    fake = FakeLlamaSlotClient(cfg.snapshot_dir)
    app = create_app(config=cfg, llama_client=fake)

    with TestClient(app) as client:
        for text in [
            "東京に住んでいて、職業は組み込みエンジニアです。",
            "趣味はコーヒーです。好きな食べ物はサーモンのお寿司です。",
            "アレルギーが出て、仕事はクラウド担当になりました。",
        ]:
            res = client.post("/v1/chat/completions", json={"user": "alice", "messages": [{"role": "user", "content": text}]})
            assert res.status_code == 200
            assert res.json()["x_cag_meta"]["dream_triggered"] is None

        # Wait for idle_timer to fire
        import time

        time.sleep(0.35)

        mem = client.get("/admin/memory/alice").json()
        assert mem["buffer"] == []
        assert mem["hot_base"] == {
            "居住地": "東京",
            "仕事": "クラウドAI基盤",
            "アレルギー": "魚介アレルギー",
        }
        assert len(mem["cold_rag"]) == 1
        assert mem["cold_rag"][0]["key"] == "趣味"

        jsonl = client.get("/admin/memory/alice/cold_rag.jsonl")
        assert jsonl.status_code == 200
        assert "コーヒー" in jsonl.text

        logs = client.get("/admin/dream_log").json()["dream_log"]
        assert len(logs) == 1
        assert logs[0]["trigger"] == "idle_timer"
        assert logs[0]["mode"] == "llm_consolidate"


def test_deterministic_fallback_and_nightly_batch_and_user_isolation(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, idle_dream_sec=0.0, max_hot_keys=2)
    fake = FakeLlamaSlotClient(cfg.snapshot_dir, fail_consolidate_json=True)
    app = create_app(config=cfg, llama_client=fake)

    with TestClient(app) as client:
        client.post(
            "/v1/chat/completions",
            json={
                "user": "alice",
                "messages": [{"role": "user", "content": "東京に住んでいます。趣味はコーヒーです。好きな食べ物はサーモンのお寿司です。"}],
            },
        )
        client.post("/v1/chat/completions", json={"user": "bob", "messages": [{"role": "user", "content": "福岡に住んでいます。"}]})

        batch = client.post("/admin/dream_all", json={"force": False}).json()["batch_results"]
        assert len(batch) == 2
        assert all(b["trigger"] == "nightly_batch" and b["mode"] == "deterministic_fallback" for b in batch)

        alice_mem = client.get("/admin/memory/alice").json()
        bob_mem = client.get("/admin/memory/bob").json()
        assert len(alice_mem["hot_base"]) == 2
        assert len(alice_mem["cold_rag"]) == 1
        assert bob_mem["hot_base"] == {"居住地": "福岡"}
        assert "東京" not in json.dumps(bob_mem, ensure_ascii=False)


def test_streaming_sse_and_api_key_auth(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, idle_dream_sec=0.0, api_key="secret-token")
    fake = FakeLlamaSlotClient(cfg.snapshot_dir)
    app = create_app(config=cfg, llama_client=fake)

    with TestClient(app) as client:
        # Unauthorized request must fail with 401
        r_unauth = client.get("/v1/models")
        assert r_unauth.status_code == 401

        headers = {"Authorization": "Bearer secret-token", "X-User-Id": "stream_user"}
        r_models = client.get("/v1/models", headers=headers)
        assert r_models.status_code == 200
        assert r_models.json()["data"][0]["id"] == cfg.model_id

        with client.stream(
            "POST",
            "/v1/chat/completions",
            headers=headers,
            json={"stream": True, "messages": [{"role": "user", "content": "福岡に住んでいます。"}]},
        ) as resp:
            assert resp.status_code == 200
            chunks = b"".join(resp.iter_bytes())
        assert b"[DONE]" in chunks

        mem = client.get("/admin/memory/stream_user", headers=headers).json()
        assert len(mem["buffer"]) == 1
        assert mem["buffer"][0]["value"] == "福岡"


def test_history_checkpoint_windowing_and_config_update(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, idle_dream_sec=0.0, history_checkpoint_turns=2)
    fake = FakeLlamaSlotClient(cfg.snapshot_dir)
    app = create_app(config=cfg, llama_client=fake)

    engine = app.state.engine
    # 5 messages (2.5 turns) with checkpoint=2 (chunk=4) -> slices cleanly at index 4
    msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(5)]
    windowed = engine.apply_history_checkpoint(msgs)
    assert [m["content"] for m in windowed] == ["m4"]

    with TestClient(app) as client:
        up = client.post("/admin/config", json={"overflow_policy": "dream_now", "max_hot_keys": 5})
        assert up.status_code == 200
        assert up.json()["overflow_policy"] == "dream_now"
        assert up.json()["max_hot_keys"] == 5


def test_openwebui_meta_task_and_multimodal_content(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, idle_dream_sec=0.0)
    fake = FakeLlamaSlotClient(cfg.snapshot_dir)
    app = create_app(config=cfg, llama_client=fake)

    with TestClient(app) as client:
        # 1) Open WebUI title generation task must NOT trigger fact extraction
        r_meta = client.post(
            "/v1/chat/completions",
            json={
                "user": "webui_user",
                "messages": [{"role": "user", "content": "### Task:\nGenerate a concise title for: 東京に住んでいます。"}],
            },
        )
        assert r_meta.status_code == 200
        assert r_meta.json()["x_cag_meta"]["extracted_facts"] == []

        # 2) Multimodal list content should extract plain text cleanly
        r_mm = client.post(
            "/v1/chat/completions",
            json={
                "user": "webui_user",
                "messages": [{"role": "user", "content": [{"type": "text", "text": "福岡に住んでいます。"}]}],
            },
        )
        assert r_mm.status_code == 200
        assert r_mm.json()["x_cag_meta"]["extracted_facts"] == [{"key": "居住地", "value": "福岡"}]
