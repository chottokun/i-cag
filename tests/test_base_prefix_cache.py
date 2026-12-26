from __future__ import annotations

import logging
import re
from pathlib import Path

import pytest

from cag_gateway.config import GatewayConfig
from cag_gateway.memory import (
    CHANNEL_JUDGE_CONTRACT_PROMPT,
    CHANNEL_MEMORY_CONTRACT_PROMPT,
    CHANNEL_MIXED_MEMORY_CONTRACT_PROMPT,
    JUDGE_CONTRACT_PROMPT,
    MEMORY_CONTRACT_PROMPT,
    MemoryEngine,
)
from cag_gateway.store import SQLiteMemoryStore
from tests.fakes import FakeLlamaSlotClient, make_config


def _setup(
    tmp_path: Path,
    *,
    mix_user_memory_in_channel: bool = False,
    enable_base_prefix_cache: bool = True,
    simulate_full_lcp: bool = False,
    fail_restore_filenames: set[str] | None = None,
    llama_cls: type[FakeLlamaSlotClient] = FakeLlamaSlotClient,
) -> tuple[MemoryEngine, SQLiteMemoryStore, FakeLlamaSlotClient]:
    cfg = make_config(
        tmp_path,
        mix_user_memory_in_channel=mix_user_memory_in_channel,
        enable_base_prefix_cache=enable_base_prefix_cache,
    )
    store = SQLiteMemoryStore(cfg.data_dir / "mem.db", cfg.snapshot_dir)
    llama = llama_cls(
        cfg.snapshot_dir,
        simulate_full_lcp=simulate_full_lcp,
        fail_restore_filenames=fail_restore_filenames,
    )
    engine = MemoryEngine(cfg, store, llama)
    return engine, store, llama


# ---------------------------------------------------------------------------
# 1. Config toggle
# ---------------------------------------------------------------------------
def test_enable_base_prefix_cache_default_and_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAG_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("CAG_SNAPSHOT_DIR", str(tmp_path / "s"))
    monkeypatch.delenv("CAG_CONFIG_PATH", raising=False)
    monkeypatch.delenv("CAG_ENABLE_BASE_PREFIX_CACHE", raising=False)

    cfg = GatewayConfig.load()
    assert cfg.enable_base_prefix_cache is True

    monkeypatch.setenv("CAG_ENABLE_BASE_PREFIX_CACHE", "false")
    assert GatewayConfig.load().enable_base_prefix_cache is False

    monkeypatch.setenv("CAG_ENABLE_BASE_PREFIX_CACHE", "true")
    assert GatewayConfig.load().enable_base_prefix_cache is True


# ---------------------------------------------------------------------------
# 2. Invariant prefix reordering & speaker-switch / memory-update LCP
# ---------------------------------------------------------------------------
def test_invariant_prefix_order_matches_rendered_prompt(tmp_path: Path) -> None:
    engine, store, _ = _setup(tmp_path, mix_user_memory_in_channel=True)
    store.commit_dream_result("alice", {"居住地": "東京"}, [], trigger="manual", mode="test", merged_buf_items=0, scope_type="user")
    store.append_facts("alice", [{"key": "趣味", "value": "読書"}], scope_type="user")
    store.commit_dream_result("ch1", {"議題": "計画"}, [], trigger="manual", mode="test", merged_buf_items=0, scope_type="channel")

    # DM: JUDGE_CONTRACT_PROMPT sits above volatile memory/buffer
    dm_prefix = engine._build_invariant_base_prefix("dm", persona_header="人格X", include_judge=True)
    assert dm_prefix == "\n".join(["人格X", "", MEMORY_CONTRACT_PROMPT, "", JUDGE_CONTRACT_PROMPT])
    dm_prompt = engine.build_system_prompt("alice", persona_header="人格X", include_judge=True)
    assert dm_prompt.startswith(dm_prefix + "\n\n### ユーザーに関する参考記憶")
    assert dm_prompt.index(JUDGE_CONTRACT_PROMPT) < dm_prompt.index("- 居住地: 東京")
    assert dm_prompt.index(JUDGE_CONTRACT_PROMPT) < dm_prompt.index("- [1] 趣味: 読書")

    # Channel mixed: speaker_line sits below contracts
    ch_mixed_prefix = engine._build_invariant_base_prefix("channel_mixed", persona_header="人格X", include_judge=True)
    assert ch_mixed_prefix == "\n".join(["人格X", "", CHANNEL_MIXED_MEMORY_CONTRACT_PROMPT, "", CHANNEL_JUDGE_CONTRACT_PROMPT])
    ch_mixed_a = engine.build_system_prompt("alice", persona_header="人格X", include_judge=True, channel_id="ch1", speaker_name="アリス")
    ch_mixed_b = engine.build_system_prompt("bob", persona_header="人格X", include_judge=True, channel_id="ch1", speaker_name="ボブ")
    assert ch_mixed_a.startswith(ch_mixed_prefix + "\n\n今あなたと話しているのは アリス です。「私」は アリス を指します。")
    assert ch_mixed_b.startswith(ch_mixed_prefix + "\n\n今あなたと話しているのは ボブ です。「私」は ボブ を指します。")

    # Channel plain: speaker_line sits below contracts
    engine.config.mix_user_memory_in_channel = False
    ch_plain_prefix = engine._build_invariant_base_prefix("channel_plain", persona_header="人格X", include_judge=True)
    assert ch_plain_prefix == "\n".join(["人格X", "", CHANNEL_MEMORY_CONTRACT_PROMPT, "", CHANNEL_JUDGE_CONTRACT_PROMPT])
    ch_plain = engine.build_system_prompt("alice", persona_header="人格X", include_judge=True, channel_id="ch1", speaker_name="アリス")
    assert ch_plain.startswith(ch_plain_prefix + "\n\n今あなたと話しているのは アリス です。「私」は アリス を指します。")


@pytest.mark.asyncio
async def test_speaker_switch_and_dm_memory_update_reuse_compiled_prefix(tmp_path: Path) -> None:
    engine, store, _ = _setup(tmp_path, mix_user_memory_in_channel=True, simulate_full_lcp=True)
    ch_prefix = engine._build_invariant_base_prefix("channel_mixed", persona_header="人格X", include_judge=True)

    # Speaker A cold turn builds base_prefix_channel_mixed_*.bin
    await engine.chat(
        "alice",
        [{"role": "system", "content": "人格X"}, {"role": "user", "content": "こんにちは"}],
        channel_id="ch1",
        speaker_name="アリス",
    )
    # Speaker B cold turn restores base_prefix_channel_mixed_*.bin and hits full invariant prefix LCP
    res_b = await engine.chat(
        "bob", [{"role": "system", "content": "人格X"}, {"role": "user", "content": "おはよう"}], channel_id="ch1", speaker_name="ボブ"
    )
    assert res_b["timings"]["cache_n"] >= len(ch_prefix)

    # DM memory update keeps prefix up to end of JUDGE_CONTRACT_PROMPT
    dm_prefix = engine._build_invariant_base_prefix("dm", persona_header="人格X", include_judge=True)
    await engine.chat("carol", [{"role": "system", "content": "人格X"}, {"role": "user", "content": "初回"}])
    store.append_facts("carol", [{"key": "ペット", "value": "柴犬"}], scope_type="user")
    res_c2 = await engine.chat("carol", [{"role": "system", "content": "人格X"}, {"role": "user", "content": "続き"}])
    assert res_c2["timings"]["cache_n"] >= len(dm_prefix)


# ---------------------------------------------------------------------------
# 3. Naming, digest invalidation, and stale cleanup
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_base_prefix_naming_invalidation_and_stale_cleanup(tmp_path: Path) -> None:
    engine, store, _ = _setup(tmp_path, mix_user_memory_in_channel=False)

    # DM snapshot naming (12 hex chars)
    name_dm_1, _ = engine._base_prefix_snapshot_name("dm", persona_header="人格1")
    assert re.fullmatch(r"base_prefix_dm_[0-9a-f]{12}\.bin", name_dm_1)

    # Digest changes when persona changes
    name_dm_2, _ = engine._base_prefix_snapshot_name("dm", persona_header="人格2")
    assert name_dm_2 != name_dm_1

    # Digest changes when model_id changes
    engine.config.model_id = "other-model"
    name_dm_model, _ = engine._base_prefix_snapshot_name("dm", persona_header="人格1")
    assert name_dm_model != name_dm_1

    # Channel plain and channel mixed snapshots live separately and do not delete each other
    assert await engine._ensure_base_prefix_unlocked("channel_plain", persona_header="人格1") is True
    assert await engine._ensure_base_prefix_unlocked("dm", persona_header="人格1") is True
    plain_files = list(store.snapshot_dir.glob("base_prefix_channel_plain_*.bin"))
    dm_files = list(store.snapshot_dir.glob("base_prefix_dm_*.bin"))
    assert len(plain_files) == 1
    assert len(dm_files) == 1

    # Saving a new digest for dm removes only stale dm snapshot, leaving channel_plain intact
    expected_dm_2, _ = engine._base_prefix_snapshot_name("dm", persona_header="人格2")
    assert await engine._ensure_base_prefix_unlocked("dm", persona_header="人格2") is True
    dm_files_after = list(store.snapshot_dir.glob("base_prefix_dm_*.bin"))
    assert len(dm_files_after) == 1
    assert dm_files_after[0].name == expected_dm_2
    assert plain_files[0].exists()


# ---------------------------------------------------------------------------
# 4. Lazy build, restore on miss, skip when doc mounted or disabled
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_base_prefix_skipped_when_disabled_or_doc_mounted(tmp_path: Path) -> None:
    # Disabled via config flag
    engine_off, store_off, llama_off = _setup(tmp_path / "off", enable_base_prefix_cache=False)
    await engine_off.chat("alice", [{"role": "user", "content": "hi"}])
    assert list(store_off.snapshot_dir.glob("base_prefix_*.bin")) == []
    assert not any(str(p.get("filename", "")).startswith("base_prefix_") for _, p in llama_off.slot_actions)

    # Mounted doc skips base_prefix snapshot
    engine_doc, store_doc, llama_doc = _setup(tmp_path / "doc", enable_base_prefix_cache=True)
    await engine_doc.register_doc("参照ドキュメント", doc_id="doc1")
    await engine_doc.mount_doc("alice", "doc1")
    llama_doc.slot_actions.clear()
    await engine_doc.chat("alice", [{"role": "user", "content": "質問"}])
    assert list(store_doc.snapshot_dir.glob("base_prefix_*.bin")) == []
    assert not any(str(p.get("filename", "")).startswith("base_prefix_") for _, p in llama_doc.slot_actions)


# ---------------------------------------------------------------------------
# 5. Fallback paths (restore fail, build fail, save fail)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_base_prefix_restore_failure_rebuilds_cleanly(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    engine, store, llama = _setup(tmp_path)
    name, _ = engine._base_prefix_snapshot_name("dm")
    snap_path = store.snapshot_dir / name
    snap_path.write_bytes(b"CORRUPT")
    llama.fail_restore_filenames.add(name)

    with caplog.at_level(logging.WARNING):
        ok = await engine._ensure_base_prefix_unlocked("dm")

    assert ok is True
    assert any("base prefix restore failed; rebuilding" in r.message for r in caplog.records)
    assert snap_path.exists()
    assert snap_path.read_bytes() == b"FAKE_KV_SNAPSHOT"


@pytest.mark.asyncio
async def test_base_prefix_build_and_save_failures_fall_back_to_uncached_prefill(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _FailBuildLlama(FakeLlamaSlotClient):
        async def complete(self, messages, **kwargs):  # type: ignore[override]
            if kwargs.get("max_tokens") == 1:
                raise RuntimeError("boom during prefill")
            return await super().complete(messages, **kwargs)

    engine_b, store_b, llama_b = _setup(tmp_path / "build_fail", llama_cls=_FailBuildLlama)
    name_b, _ = engine_b._base_prefix_snapshot_name("dm")
    snap_b = store_b.snapshot_dir / name_b

    with caplog.at_level(logging.WARNING):
        res = await engine_b.chat("alice", [{"role": "user", "content": "通常会話"}])

    assert res["choices"][0]["message"]["content"]
    assert not snap_b.exists()
    assert any("base prefix build failed" in r.message for r in caplog.records)
    assert ("erase", {}) in llama_b.slot_actions

    class _FailSaveLlama(FakeLlamaSlotClient):
        async def chat_slot_action(self, action: str, payload=None):  # type: ignore[override]
            if action == "save" and payload and str(payload.get("filename", "")).startswith("base_prefix_"):
                (self.snapshot_dir / str(payload["filename"])).write_bytes(b"PARTIAL")
                raise RuntimeError("disk full")
            return await super().chat_slot_action(action, payload)

    engine_s, store_s, _ = _setup(tmp_path / "save_fail", llama_cls=_FailSaveLlama)
    name_s, _ = engine_s._base_prefix_snapshot_name("dm")
    snap_s = store_s.snapshot_dir / name_s

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        ok_s = await engine_s._ensure_base_prefix_unlocked("dm")

    assert ok_s is False
    assert not snap_s.exists()
    assert any("base prefix build failed" in r.message for r in caplog.records)
