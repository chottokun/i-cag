from __future__ import annotations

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
    app, _ = _app(tmp_path, api_key="k")
    with TestClient(app) as c:
        assert c.get("/admin/dream_log", headers={"Authorization": "Basic k"}).status_code == 401
        assert c.get("/admin/dream_log", headers={"Authorization": "Bearer nope"}).status_code == 401
        assert c.post("/admin/dream/alice", headers={"Authorization": "Bearer nope"}).status_code == 401
        assert c.get("/admin/dream_log", headers={"Authorization": "Bearer k"}).status_code == 200


def test_manual_dream_endpoint_and_top_p_stop_passthrough(tmp_path) -> None:
    app, _ = _app(tmp_path)
    fake = app.state.llama
    with TestClient(app) as c:
        r = c.post(
            "/v1/chat/completions",
            json={"user": "alice", "top_p": 0.5, "stop": ["\n"], "messages": [{"role": "user", "content": "松江市に住んでいます"}]},
        )
        assert r.status_code == 200
        assert r.json()["model"] == app.state.config.model_id
        d = c.post("/admin/dream/alice").json()
        assert d["trigger"] == "manual_endpoint"
        assert c.get("/admin/memory/alice").json()["hot_base"] == {
            "居住地": "松江市",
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
