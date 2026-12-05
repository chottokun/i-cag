from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from cag_gateway.config import GatewayConfig
from cag_gateway.memory import MemoryEngine
from cag_gateway.store import SQLiteMemoryStore
from tests.fakes import FakeLlamaSlotClient, make_config


def _engine(tmp_path: Path, **cfg_over: Any) -> tuple[MemoryEngine, FakeLlamaSlotClient]:
    cfg = make_config(tmp_path, **cfg_over)
    store = SQLiteMemoryStore(cfg.data_dir / "m.db", cfg.snapshot_dir)
    fake = FakeLlamaSlotClient(cfg.snapshot_dir)
    return MemoryEngine(cfg, store, fake), fake


def _calls_with_user(fake: FakeLlamaSlotClient, needle: str) -> list[dict[str, Any]]:
    return [c for c in fake.calls if c["kind"] == "complete" and needle in c["messages"][-1]["content"]]


async def test_consolidate_thinking_on_by_default(tmp_path: Path) -> None:
    engine, fake = _engine(tmp_path)
    await engine.consolidate_with_llm({"居住地": "松江市"}, [{"key": "趣味", "value": "コーヒー"}])
    calls = _calls_with_user(fake, "現在のホット記憶")
    assert len(calls) == 1
    assert calls[0]["extra_params"] == {"chat_template_kwargs": {"enable_thinking": True}}
    assert calls[0]["max_tokens"] == 1600


async def test_consolidate_thinking_off(tmp_path: Path) -> None:
    engine, fake = _engine(tmp_path, dream_thinking=False)
    await engine.consolidate_with_llm({"居住地": "松江市"}, [{"key": "趣味", "value": "コーヒー"}])
    calls = _calls_with_user(fake, "現在のホット記憶")
    assert len(calls) == 1
    assert calls[0]["extra_params"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert calls[0]["max_tokens"] == 400


async def test_dream_prefix_stub_matches_thinking_setting(tmp_path: Path) -> None:
    engine, fake = _engine(tmp_path, dream_thinking=False)
    await engine.consolidate_with_llm({"居住地": "松江市"}, [{"key": "趣味", "value": "コーヒー"}])
    stubs = _calls_with_user(fake, "(consolidation standby)")
    assert len(stubs) == 1
    assert stubs[0]["extra_params"] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_snapshot_name_depends_on_thinking_mode(tmp_path: Path) -> None:
    engine_on, _ = _engine(tmp_path / "on", dream_thinking=True)
    engine_off, _ = _engine(tmp_path / "off", dream_thinking=False)
    engine_on2, _ = _engine(tmp_path / "on2", dream_thinking=True)
    assert engine_on._dream_snapshot_name() != engine_off._dream_snapshot_name()
    assert engine_on._dream_snapshot_name() == engine_on2._dream_snapshot_name()


def _load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> GatewayConfig:
    monkeypatch.setenv("CAG_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("CAG_SNAPSHOT_DIR", str(tmp_path / "s"))
    monkeypatch.delenv("CAG_CONFIG_PATH", raising=False)
    return GatewayConfig.load()


def test_dream_thinking_default_true(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CAG_DREAM_THINKING", raising=False)
    assert _load(tmp_path, monkeypatch).dream_thinking is True


@pytest.mark.parametrize("raw", ["false", "0", "no", "OFF"])
def test_dream_thinking_env_false_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("CAG_DREAM_THINKING", raw)
    assert _load(tmp_path, monkeypatch).dream_thinking is False


@pytest.mark.parametrize("raw", ["true", "1", "yes", "On"])
def test_dream_thinking_env_true_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("CAG_DREAM_THINKING", raw)
    assert _load(tmp_path, monkeypatch).dream_thinking is True


def test_dream_thinking_env_invalid_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAG_DREAM_THINKING", "maybe")
    with pytest.raises(ValueError, match="Invalid boolean"):
        _load(tmp_path, monkeypatch)


def test_dream_thinking_from_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAG_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("CAG_SNAPSHOT_DIR", str(tmp_path / "s"))
    monkeypatch.delenv("CAG_DREAM_THINKING", raising=False)
    yml = tmp_path / "config.yaml"
    yml.write_text("dream_thinking: false\n", encoding="utf-8")
    assert GatewayConfig.load(yml).dream_thinking is False


async def test_dream_timeout_applied_only_to_dream_calls(tmp_path: Path) -> None:
    engine, fake = _engine(tmp_path, dream_timeout_sec=450.0)
    await engine.chat("u1", [{"role": "user", "content": "東京に住んでいます。"}])
    await engine.dream_compact("u1")

    stub_calls = _calls_with_user(fake, "(consolidation standby)")
    consolidate_calls = _calls_with_user(fake, "現在のホット記憶")
    extract_calls = [c for c in fake.calls if c["kind"] == "complete" and "JSON抽出器" in c["messages"][0]["content"]]
    prewarm_calls = _calls_with_user(fake, "記憶を整理しました。")
    chat_calls = [c for c in _calls_with_user(fake, "東京に住んでいます。") if c["slot"] == engine.config.chat_slot]

    assert len(stub_calls) == 1
    assert stub_calls[0]["timeout"] == 450.0
    assert len(consolidate_calls) == 1
    assert consolidate_calls[0]["timeout"] == 450.0
    assert len(extract_calls) == 1
    assert extract_calls[0]["timeout"] is None
    assert len(prewarm_calls) == 1
    assert prewarm_calls[0]["timeout"] is None
    assert len(chat_calls) == 1
    assert chat_calls[0]["timeout"] is None
