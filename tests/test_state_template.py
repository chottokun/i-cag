from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from cag_gateway.config import GatewayConfig
from cag_gateway.memory import JUDGE_REMINDER, WEEKDAY_JA, MemoryEngine, render_state_template
from cag_gateway.store import SQLiteMemoryStore
from tests.fakes import FakeLlamaSlotClient, make_config


def _setup_engine(
    tmp_path: Path,
    *,
    state_template: str | None = None,
    state_template_file: Path | None = None,
) -> tuple[MemoryEngine, SQLiteMemoryStore]:
    cfg = make_config(tmp_path, state_template=state_template, state_template_file=state_template_file)
    store = SQLiteMemoryStore(cfg.data_dir / "mem.db", cfg.snapshot_dir)
    llama = FakeLlamaSlotClient(cfg.snapshot_dir)
    engine = MemoryEngine(cfg, store, llama)
    return engine, store


# ---------------------------------------------------------------------------
# 1. render_state_template unit tests
# ---------------------------------------------------------------------------
def test_render_state_template_replaces_all_placeholders() -> None:
    jst = timezone(timedelta(hours=9))
    now = datetime(2026, 12, 7, 12, 34, 56, tzinfo=jst)  # 2026-12-07 is Monday
    tpl = "現在: {{date}} ({{weekday}}) {{time}}"
    assert render_state_template(tpl, now=now) == "現在: 2026-12-07 (月曜日) 12:34"


@pytest.mark.parametrize(
    ("day", "expected_weekday"),
    [
        (7, "月曜日"),
        (8, "火曜日"),
        (9, "水曜日"),
        (10, "木曜日"),
        (11, "金曜日"),
        (12, "土曜日"),
        (13, "日曜日"),
    ],
)
def test_render_state_template_all_weekdays(day: int, expected_weekday: str) -> None:
    now = datetime(2026, 12, day, 9, 5)
    assert WEEKDAY_JA[now.weekday()] == expected_weekday
    assert render_state_template("{{weekday}}", now=now) == expected_weekday


def test_render_state_template_unknown_repeated_and_plain() -> None:
    now = datetime(2026, 12, 7, 8, 9)
    assert render_state_template("{{unknown}} {{date}}", now=now) == "{{unknown}} 2026-12-07"
    assert render_state_template("{{date}}/{{date}} {{time}}-{{time}}", now=now) == "2026-12-07/2026-12-07 08:09-08:09"
    assert render_state_template("プレースホルダなし", now=now) == "プレースホルダなし"


def test_render_state_template_default_now_uses_local_time() -> None:
    rendered = render_state_template("{{date}} {{time}} {{weekday}}")
    assert "{{date}}" not in rendered
    assert "{{time}}" not in rendered
    assert "{{weekday}}" not in rendered


# ---------------------------------------------------------------------------
# 2. Config env loading tests
# ---------------------------------------------------------------------------
def test_config_state_template_defaults_and_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAG_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("CAG_SNAPSHOT_DIR", str(tmp_path / "s"))
    monkeypatch.delenv("CAG_CONFIG_PATH", raising=False)
    monkeypatch.delenv("CAG_STATE_TEMPLATE", raising=False)
    monkeypatch.delenv("CAG_STATE_TEMPLATE_FILE", raising=False)

    cfg = GatewayConfig.load()
    assert cfg.state_template is None
    assert cfg.state_template_file is None

    tpl_file = tmp_path / "state.txt"
    monkeypatch.setenv("CAG_STATE_TEMPLATE", "日時: {{date}} {{time}}")
    monkeypatch.setenv("CAG_STATE_TEMPLATE_FILE", str(tpl_file))
    cfg2 = GatewayConfig.load()
    assert cfg2.state_template == "日時: {{date}} {{time}}"
    assert cfg2.state_template_file == tpl_file


# ---------------------------------------------------------------------------
# 3. Loader tests (_load_state_template)
# ---------------------------------------------------------------------------
def test_load_state_template_inline_priority_and_file_fallback(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    tpl_file = tmp_path / "state.txt"
    tpl_file.write_text("file: {{date}}\n", encoding="utf-8")

    # Inline wins over file
    cfg_both = make_config(tmp_path, state_template="  inline: {{time}}  ", state_template_file=tpl_file)
    assert MemoryEngine._load_state_template(cfg_both) == "inline: {{time}}"

    # Whitespace-only inline falls back to file
    cfg_ws_inline = make_config(tmp_path, state_template="   \n", state_template_file=tpl_file)
    assert MemoryEngine._load_state_template(cfg_ws_inline) == "file: {{date}}"

    # Neither set -> None
    cfg_none = make_config(tmp_path)
    assert MemoryEngine._load_state_template(cfg_none) is None

    # Missing file -> warning + None
    missing = tmp_path / "missing.txt"
    cfg_missing = make_config(tmp_path, state_template_file=missing)
    with caplog.at_level(logging.WARNING):
        assert MemoryEngine._load_state_template(cfg_missing) is None
    assert "Failed to read state_template_file" in caplog.text

    # Empty file -> warning + None
    empty = tmp_path / "empty.txt"
    empty.write_text("  \n\t ", encoding="utf-8")
    cfg_empty = make_config(tmp_path, state_template_file=empty)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert MemoryEngine._load_state_template(cfg_empty) is None
    assert "state_template_file is empty" in caplog.text


# ---------------------------------------------------------------------------
# 4. _prepare_messages placement tests
# ---------------------------------------------------------------------------
def test_prepare_messages_without_state_template_is_byte_identical(tmp_path: Path) -> None:
    engine, _ = _setup_engine(tmp_path)
    msgs = [{"role": "user", "content": "こんにちは"}]
    prepared, last_u = engine._prepare_messages("u1", msgs, include_judge=True)

    assert last_u == "こんにちは"
    assert prepared[0]["role"] == "system"
    assert prepared[-1] == {"role": "user", "content": f"こんにちは{JUDGE_REMINDER}"}


def test_prepare_messages_dm_with_state_template(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    engine_plain, _ = _setup_engine(tmp_path / "plain")
    engine_state, _ = _setup_engine(tmp_path / "state", state_template="現在時刻: {{date}} {{time}}")

    monkeypatch.setattr("cag_gateway.memory.render_state_template", lambda _tpl: "[STATE] 2026-12-07 12:34")

    msgs = [{"role": "user", "content": "元気？"}]
    prep_plain, _ = engine_plain._prepare_messages("u1", msgs, include_judge=True)
    prep_state, last_u = engine_state._prepare_messages("u1", msgs, include_judge=True)

    assert last_u == "元気？"
    # System prompt must be completely unchanged
    assert prep_state[0] == prep_plain[0]
    assert "[STATE]" not in prep_state[0]["content"]

    expected_user_content = f"元気？\n\n[STATE] 2026-12-07 12:34{JUDGE_REMINDER}"
    assert prep_state[-1]["content"] == expected_user_content


def test_prepare_messages_channel_with_buffer_and_state_template(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    engine, store = _setup_engine(tmp_path, state_template="現在時刻: {{date}}")
    store.append_facts("ch1", [{"key": "今日の予定", "value": "15時に会議"}], scope_type="channel", actor_user_id="taro")
    volatile_block = engine._build_channel_volatile_buffer_block("taro", "ch1")
    assert volatile_block is not None

    monkeypatch.setattr("cag_gateway.memory.render_state_template", lambda _tpl: "[STATE] 2026-12-07")

    msgs = [{"role": "user", "content": "会議いつだっけ？"}]
    prepared, last_u = engine._prepare_messages(
        "taro",
        msgs,
        include_judge=True,
        channel_id="ch1",
        speaker_name="タロウ",
    )

    assert last_u == "会議いつだっけ？"
    assert "[STATE]" not in prepared[0]["content"]
    expected = f"会議いつだっけ？\n\n{volatile_block}\n\n[STATE] 2026-12-07{JUDGE_REMINDER}"
    assert prepared[-1]["content"] == expected


def test_prepare_messages_skips_state_when_no_user_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    engine, _ = _setup_engine(tmp_path, state_template="現在時刻: {{date}}")
    monkeypatch.setattr("cag_gateway.memory.render_state_template", lambda _tpl: "[STATE] 2026-12-07")

    msgs = [{"role": "assistant", "content": "先の応答"}]
    with caplog.at_level(logging.WARNING):
        prepared, last_u = engine._prepare_messages("u1", msgs, include_judge=True)

    assert last_u == ""
    assert "[STATE]" not in prepared[0]["content"]
    assert "skipping state injection" in caplog.text
