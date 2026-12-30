from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

OverflowPolicy = Literal["defer_to_idle_or_batch", "dream_now"]


def _parse_bool(val: str) -> bool:
    lowered = val.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean value: {val!r}")


class GatewayConfig(BaseModel):
    llama_url: str = Field(default="http://127.0.0.1:8086")
    model_id: str = Field(default="gemma-4-e4b-cag-bot")
    api_key: str | None = Field(default=None)
    allow_no_auth: bool = Field(default=False)
    system_prompt_file: Path | None = Field(default=None)
    state_template: str | None = Field(default=None)
    state_template_file: Path | None = Field(default=None)

    data_dir: Path = Field(default=Path("./data"))
    snapshot_dir: Path = Field(default=Path("./data/snapshots"))

    chat_slot: int = Field(default=0, ge=0)
    extract_slot: int = Field(default=1, ge=0)

    max_hot_keys: int = Field(default=30, ge=1)
    max_buffer_items: int = Field(default=10, ge=1)
    idle_dream_sec: float = Field(default=900.0, ge=0.0)
    overflow_policy: OverflowPolicy = Field(default="defer_to_idle_or_batch")
    dream_thinking: bool = Field(default=True)
    dream_timeout_sec: float = Field(default=300.0, gt=0.0)

    history_checkpoint_turns: int = Field(default=0, ge=0)
    request_timeout_sec: float = Field(default=120.0, gt=0.0)
    doc_snapshot_budget_bytes: int = Field(default=1024 * 1024 * 1024, ge=0)
    doc_prefill_timeout_sec: float = Field(default=300.0, gt=0.0)
    mix_user_memory_in_channel: bool = Field(default=False)
    enable_base_prefix_cache: bool = Field(default=True)

    @model_validator(mode="after")
    def _validate_distinct_slots(self) -> GatewayConfig:
        if self.chat_slot == self.extract_slot:
            raise ValueError("chat_slot and extract_slot must be distinct to prevent KV cache pollution.")
        return self

    @classmethod
    def load(cls, config_path: str | Path | None = None) -> GatewayConfig:
        data: dict = {}
        cfg_file = config_path or os.environ.get("CAG_CONFIG_PATH")
        if cfg_file:
            p = Path(cfg_file)
            if p.exists():
                loaded = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
                if isinstance(loaded, dict):
                    data.update(loaded)

        env_map: dict[str, tuple[str, Callable[[str], Any]]] = {
            "CAG_LLAMA_URL": ("llama_url", str),
            "CAG_MODEL_ID": ("model_id", str),
            "CAG_API_KEY": ("api_key", str),
            "CAG_ALLOW_NO_AUTH": ("allow_no_auth", _parse_bool),
            "CAG_SYSTEM_PROMPT_FILE": ("system_prompt_file", Path),
            "CAG_STATE_TEMPLATE": ("state_template", str),
            "CAG_STATE_TEMPLATE_FILE": ("state_template_file", Path),
            "CAG_DATA_DIR": ("data_dir", Path),
            "CAG_SNAPSHOT_DIR": ("snapshot_dir", Path),
            "CAG_CHAT_SLOT": ("chat_slot", int),
            "CAG_EXTRACT_SLOT": ("extract_slot", int),
            "CAG_MAX_HOT_KEYS": ("max_hot_keys", int),
            "CAG_MAX_BUFFER_ITEMS": ("max_buffer_items", int),
            "CAG_IDLE_DREAM_SEC": ("idle_dream_sec", float),
            "CAG_OVERFLOW_POLICY": ("overflow_policy", str),
            "CAG_DREAM_THINKING": ("dream_thinking", _parse_bool),
            "CAG_DREAM_TIMEOUT_SEC": ("dream_timeout_sec", float),
            "CAG_HISTORY_CHECKPOINT_TURNS": ("history_checkpoint_turns", int),
            "CAG_REQUEST_TIMEOUT_SEC": ("request_timeout_sec", float),
            "CAG_DOC_SNAPSHOT_BUDGET_BYTES": ("doc_snapshot_budget_bytes", int),
            "CAG_DOC_PREFILL_TIMEOUT_SEC": ("doc_prefill_timeout_sec", float),
            "CAG_MIX_USER_MEMORY_IN_CHANNEL": ("mix_user_memory_in_channel", _parse_bool),
            "CAG_ENABLE_BASE_PREFIX_CACHE": ("enable_base_prefix_cache", _parse_bool),
        }
        for env_key, (field_name, caster) in env_map.items():
            val = os.environ.get(env_key)
            if val is not None and val != "":
                data[field_name] = caster(val)

        cfg = cls(**data)
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        cfg.snapshot_dir.mkdir(parents=True, exist_ok=True)
        return cfg
