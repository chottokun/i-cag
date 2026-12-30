from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient

import cag_gateway.main as main_mod
from cag_gateway.main import create_app
from tests.fakes import FakeLlamaSlotClient, make_config


def _app(tmp_path, **over):
    cfg = make_config(tmp_path, idle_dream_sec=0.0, **over)
    return create_app(config=cfg, llama_client=FakeLlamaSlotClient(cfg.snapshot_dir)), cfg


def test_health_does_not_require_auth(tmp_path) -> None:
    app, _ = _app(tmp_path, api_key="k")
    with TestClient(app) as c:
        r = c.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


def test_auth_rejects_bad_scheme_and_wrong_token(tmp_path) -> None:
    app, _ = _app(tmp_path, api_key="k", allow_no_auth=False)
    with TestClient(app) as c:
        assert c.get("/admin/dream_log", headers={"Authorization": "Basic k"}).status_code == 401
        assert c.get("/admin/dream_log", headers={"Authorization": "Bearer nope"}).status_code == 401
        assert c.post("/admin/dream/alice", headers={"Authorization": "Bearer nope"}).status_code == 401
        assert c.get("/admin/dream_log", headers={"Authorization": "Bearer k"}).status_code == 200


@pytest.mark.parametrize("api_key", [None, "", "   "])
def test_create_app_fails_closed_without_api_key(tmp_path, api_key: str | None) -> None:
    cfg = make_config(tmp_path, idle_dream_sec=0.0, api_key=api_key, allow_no_auth=False)
    with pytest.raises(RuntimeError, match="CAG_API_KEY"):
        create_app(config=cfg, llama_client=FakeLlamaSlotClient(cfg.snapshot_dir))


def test_create_app_allows_no_auth_when_opted_in(tmp_path, caplog) -> None:
    cfg = make_config(tmp_path, idle_dream_sec=0.0, api_key=None, allow_no_auth=True)
    with caplog.at_level(logging.WARNING, logger="cag_gateway.main"):
        app = create_app(config=cfg, llama_client=FakeLlamaSlotClient(cfg.snapshot_dir))
    assert any("CAG_ALLOW_NO_AUTH" in rec.message for rec in caplog.records)
    with TestClient(app) as c:
        assert c.get("/v1/models").status_code == 200


def test_verify_api_key_returns_503_if_key_cleared_at_runtime(tmp_path) -> None:
    app, cfg = _app(tmp_path, api_key="k", allow_no_auth=False)
    cfg.api_key = None
    with TestClient(app) as c:
        r = c.get("/v1/models")
        assert r.status_code == 503


def test_auth_strips_whitespace_from_configured_api_key(tmp_path) -> None:
    app, _ = _app(tmp_path, api_key="  secret-key  ", allow_no_auth=False)
    with TestClient(app) as c:
        assert c.get("/v1/models").status_code == 401
        assert c.get("/v1/models", headers={"Authorization": "Bearer secret-key"}).status_code == 200


def test_manual_dream_endpoint_and_top_p_stop_passthrough(tmp_path) -> None:
    app, _ = _app(tmp_path)
    fake = app.state.llama
    with TestClient(app) as c:
        r = c.post(
            "/v1/chat/completions",
            json={"user": "alice", "top_p": 0.5, "stop": ["\n"], "messages": [{"role": "user", "content": "東京に住んでいます"}]},
        )
        assert r.status_code == 200
        assert r.json()["model"] == app.state.config.model_id
        d = c.post("/admin/dream/alice").json()
        assert d["trigger"] == "manual_endpoint"
        assert c.get("/admin/memory/alice").json()["hot_base"] == {
            "居住地": "東京",
            "仕事": "クラウドAI基盤",
            "アレルギー": "魚介アレルギー",
        }
    assert fake.closed is True


def test_config_update_validation(tmp_path) -> None:
    app, _ = _app(tmp_path)
    with TestClient(app) as c:
        assert c.post("/admin/config", json={"max_hot_keys": 0}).status_code == 422
        assert c.post("/admin/config", json={"overflow_policy": "bad"}).status_code == 422
        r = c.post("/admin/config", json={"idle_dream_sec": 5, "max_buffer_items": 4})
        assert r.json()["idle_dream_sec"] == 5 and r.json()["max_buffer_items"] == 4


def test_x_user_id_header_takes_precedence_and_is_sanitized(tmp_path) -> None:
    app, _ = _app(tmp_path)
    with TestClient(app) as c:
        r = c.post(
            "/v1/chat/completions",
            headers={"X-User-Id": "../evil"},
            json={"user": "alice", "messages": [{"role": "user", "content": "福岡に住んでいます"}]},
        )
        assert r.json()["x_cag_meta"]["user_id"] == ".._evil"
        assert c.get("/admin/memory/alice").json()["buffer"] == []


def test_dream_log_limit_bounds(tmp_path) -> None:
    app, _ = _app(tmp_path)
    with TestClient(app) as c:
        assert c.get("/admin/dream_log?limit=0").status_code == 422
        assert c.get("/admin/dream_log?limit=501").status_code == 422
        assert c.get("/admin/dream_log?limit=1").status_code == 200


def test_main_module_has_no_import_time_app() -> None:
    assert not hasattr(main_mod, "app")


def test_dream_all_accepts_empty_body_and_max_completion_tokens(tmp_path) -> None:
    app, _ = _app(tmp_path)
    fake = app.state.llama
    with TestClient(app) as c:
        r = c.post(
            "/v1/chat/completions",
            json={
                "user": "alice",
                "max_completion_tokens": 77,
                "presence_penalty": 0.1,  # unknown extra field should be ignored
                "messages": [{"role": "user", "content": "東京に住んでいます"}],
            },
        )
        assert r.status_code == 200
        # Empty body POST /admin/dream_all (common for cron jobs)
        b = c.post("/admin/dream_all")
        assert b.status_code == 200
        assert len(b.json()["batch_results"]) == 1
    assert fake.closed is True


def test_upstream_errors_return_openai_json(tmp_path) -> None:
    import httpx

    class FailingLlama(FakeLlamaSlotClient):
        def __init__(self, snapshot_dir, exc: Exception) -> None:
            super().__init__(snapshot_dir)
            self._exc = exc

        async def complete(self, messages, **kw):  # type: ignore[override]
            raise self._exc

    cfg = make_config(tmp_path, idle_dream_sec=0.0)
    app_timeout = create_app(config=cfg, llama_client=FailingLlama(cfg.snapshot_dir, httpx.ReadTimeout("slow")))
    with TestClient(app_timeout) as c:
        r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 504
        assert r.json()["error"]["type"] == "upstream_timeout"

    app_err = create_app(config=cfg, llama_client=FailingLlama(cfg.snapshot_dir, httpx.ConnectError("down")))
    with TestClient(app_err) as c:
        r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 502
        assert r.json()["error"]["type"] == "upstream_error"
