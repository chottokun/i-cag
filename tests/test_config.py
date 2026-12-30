from __future__ import annotations

import pytest
from pydantic import ValidationError

from cag_gateway.config import GatewayConfig


def test_same_chat_and_extract_slot_is_rejected(tmp_path) -> None:
    with pytest.raises(ValidationError, match="distinct"):
        GatewayConfig(chat_slot=1, extract_slot=1, data_dir=tmp_path, snapshot_dir=tmp_path)


def test_invalid_overflow_policy_is_rejected(tmp_path) -> None:
    with pytest.raises(ValidationError):
        GatewayConfig(overflow_policy="whatever", data_dir=tmp_path, snapshot_dir=tmp_path)  # type: ignore[arg-type]


def test_load_from_yaml_then_env_override(tmp_path, monkeypatch) -> None:
    for k in ("CAG_DATA_DIR", "CAG_SNAPSHOT_DIR", "CAG_MAX_HOT_KEYS", "CAG_OVERFLOW_POLICY", "CAG_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    yml = tmp_path / "config.yaml"
    yml.write_text(
        f"llama_url: http://y:1\nmax_hot_keys: 7\ndata_dir: {tmp_path / 'yd'}\nsnapshot_dir: {tmp_path / 'ys'}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CAG_CONFIG_PATH", str(yml))
    monkeypatch.setenv("CAG_MAX_HOT_KEYS", "12")
    monkeypatch.setenv("CAG_OVERFLOW_POLICY", "dream_now")
    monkeypatch.setenv("CAG_API_KEY", "")  # empty env must be ignored

    cfg = GatewayConfig.load()
    assert cfg.llama_url == "http://y:1"
    assert cfg.max_hot_keys == 12
    assert cfg.overflow_policy == "dream_now"
    assert cfg.api_key is None
    assert cfg.data_dir.is_dir() and cfg.snapshot_dir.is_dir()


def test_load_ignores_missing_and_non_mapping_yaml(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CAG_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("CAG_SNAPSHOT_DIR", str(tmp_path / "s"))
    cfg = GatewayConfig.load(tmp_path / "nope.yaml")
    assert cfg.max_hot_keys == 30

    lst = tmp_path / "list.yaml"
    lst.write_text("- a\n- b\n", encoding="utf-8")
    cfg2 = GatewayConfig.load(lst)
    assert cfg2.model_id == "gemma-4-e4b-cag-bot"


def test_dream_timeout_sec_default_and_env_override(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CAG_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("CAG_SNAPSHOT_DIR", str(tmp_path / "s"))
    monkeypatch.delenv("CAG_CONFIG_PATH", raising=False)
    monkeypatch.delenv("CAG_DREAM_TIMEOUT_SEC", raising=False)

    cfg = GatewayConfig.load()
    assert cfg.dream_timeout_sec == 300.0

    monkeypatch.setenv("CAG_DREAM_TIMEOUT_SEC", "450.5")
    cfg2 = GatewayConfig.load()
    assert cfg2.dream_timeout_sec == 450.5


def test_doc_budget_and_prefill_timeout_defaults_and_env_override(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CAG_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("CAG_SNAPSHOT_DIR", str(tmp_path / "s"))
    monkeypatch.delenv("CAG_CONFIG_PATH", raising=False)
    monkeypatch.delenv("CAG_DOC_SNAPSHOT_BUDGET_BYTES", raising=False)
    monkeypatch.delenv("CAG_DOC_PREFILL_TIMEOUT_SEC", raising=False)

    cfg = GatewayConfig.load()
    assert cfg.doc_snapshot_budget_bytes == 1024 * 1024 * 1024
    assert cfg.doc_prefill_timeout_sec == 300.0

    monkeypatch.setenv("CAG_DOC_SNAPSHOT_BUDGET_BYTES", "4096")
    monkeypatch.setenv("CAG_DOC_PREFILL_TIMEOUT_SEC", "120.5")
    cfg2 = GatewayConfig.load()
    assert cfg2.doc_snapshot_budget_bytes == 4096
    assert cfg2.doc_prefill_timeout_sec == 120.5


def test_mix_user_memory_in_channel_default_and_env_override(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CAG_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("CAG_SNAPSHOT_DIR", str(tmp_path / "s"))
    monkeypatch.delenv("CAG_CONFIG_PATH", raising=False)
    monkeypatch.delenv("CAG_MIX_USER_MEMORY_IN_CHANNEL", raising=False)

    cfg = GatewayConfig.load()
    assert cfg.mix_user_memory_in_channel is False

    monkeypatch.setenv("CAG_MIX_USER_MEMORY_IN_CHANNEL", "true")
    cfg2 = GatewayConfig.load()
    assert cfg2.mix_user_memory_in_channel is True

    monkeypatch.setenv("CAG_MIX_USER_MEMORY_IN_CHANNEL", "false")
    cfg3 = GatewayConfig.load()
    assert cfg3.mix_user_memory_in_channel is False


def test_allow_no_auth_default_and_env_override(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CAG_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("CAG_SNAPSHOT_DIR", str(tmp_path / "s"))
    monkeypatch.delenv("CAG_CONFIG_PATH", raising=False)
    monkeypatch.delenv("CAG_ALLOW_NO_AUTH", raising=False)

    cfg = GatewayConfig.load()
    assert cfg.allow_no_auth is False

    monkeypatch.setenv("CAG_ALLOW_NO_AUTH", "1")
    cfg2 = GatewayConfig.load()
    assert cfg2.allow_no_auth is True

    monkeypatch.setenv("CAG_ALLOW_NO_AUTH", "0")
    cfg3 = GatewayConfig.load()
    assert cfg3.allow_no_auth is False


def test_allow_no_auth_yaml_load(tmp_path, monkeypatch) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        f"data_dir: {tmp_path / 'd'}\nsnapshot_dir: {tmp_path / 's'}\nallow_no_auth: true\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CAG_CONFIG_PATH", str(cfg_file))
    monkeypatch.delenv("CAG_ALLOW_NO_AUTH", raising=False)
    cfg = GatewayConfig.load()
    assert cfg.allow_no_auth is True
