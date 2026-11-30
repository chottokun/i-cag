from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from cag_gateway.config import GatewayConfig
from cag_gateway.llama_client import LlamaSlotClient


def _cfg(tmp_path) -> GatewayConfig:
    return GatewayConfig(data_dir=tmp_path / "d", snapshot_dir=tmp_path / "s", chat_slot=0, extract_slot=1)


class Recorder:
    def __init__(self, responder=None) -> None:
        self.requests: list[httpx.Request] = []
        self.responder = responder

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.responder:
            return self.responder(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    def body(self, idx: int = -1) -> dict[str, Any]:
        return json.loads(self.requests[idx].content or b"{}")


def _client(tmp_path, recorder: Recorder) -> LlamaSlotClient:
    http = httpx.AsyncClient(transport=httpx.MockTransport(recorder), base_url="http://llama")
    return LlamaSlotClient(_cfg(tmp_path), client=http)


async def test_complete_payload_pins_slot_and_protects_reserved_keys(tmp_path) -> None:
    rec = Recorder()
    cli = _client(tmp_path, rec)
    res = await cli.complete(
        [{"role": "user", "content": "hi"}],
        slot=1,
        cache_prompt=True,
        max_tokens=10,
        temperature=0.0,
        extra_params={"id_slot": 99, "stream": True, "cache_prompt": False, "messages": [], "top_p": 0.9},
    )
    assert res["choices"][0]["message"]["content"] == "ok"
    body = rec.body()
    assert rec.requests[-1].url.path == "/v1/chat/completions"
    assert body["id_slot"] == 1
    assert body["stream"] is False
    assert body["cache_prompt"] is True
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    assert body["top_p"] == 0.9
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


async def test_complete_rejects_unknown_slot(tmp_path) -> None:
    rec = Recorder()
    cli = _client(tmp_path, rec)
    with pytest.raises(ValueError, match="Invalid slot"):
        await cli.complete([], slot=5, cache_prompt=False, max_tokens=1, temperature=0.0)
    assert rec.requests == []


async def test_complete_raises_on_http_error(tmp_path) -> None:
    cli = _client(tmp_path, Recorder(lambda r: httpx.Response(500, text="boom")))
    with pytest.raises(httpx.HTTPStatusError):
        await cli.complete([], slot=0, cache_prompt=False, max_tokens=1, temperature=0.0)


async def test_stream_chat_is_locked_to_chat_slot(tmp_path) -> None:
    sse = b'data: {"x":1}\n\ndata: [DONE]\n\n'
    rec = Recorder(lambda r: httpx.Response(200, content=sse))
    cli = _client(tmp_path, rec)
    chunks = [c async for c in cli.stream_chat([{"role": "user", "content": "hi"}], extra_params={"id_slot": 1, "stop": ["x"]})]
    assert b"".join(chunks) == sse
    body = rec.body()
    assert body["id_slot"] == 0
    assert body["stream"] is True
    assert body["stop"] == ["x"]


async def test_chat_slot_action_targets_chat_slot_only(tmp_path) -> None:
    def responder(r: httpx.Request) -> httpx.Response:
        if r.url.params.get("action") == "erase":
            return httpx.Response(200, text="")
        return httpx.Response(200, json={"n_saved": 3})

    rec = Recorder(responder)
    cli = _client(tmp_path, rec)
    assert await cli.chat_slot_action("erase") == {}
    assert await cli.chat_slot_action("save", {"filename": "u.bin"}) == {"n_saved": 3}
    assert rec.requests[-1].url.path == "/slots/0"
    assert rec.requests[-1].url.params["action"] == "save"
    assert rec.body() == {"filename": "u.bin"}
    with pytest.raises(ValueError, match="Unsupported"):
        await cli.chat_slot_action("delete")  # type: ignore[arg-type]


async def test_health_true_false_and_exception(tmp_path) -> None:
    assert await _client(tmp_path, Recorder(lambda r: httpx.Response(200))).health() is True
    assert await _client(tmp_path, Recorder(lambda r: httpx.Response(503))).health() is False

    def boom(r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=r)

    assert await _client(tmp_path, Recorder(boom)).health() is False


async def test_aclose_only_closes_owned_client(tmp_path) -> None:
    http = httpx.AsyncClient(transport=httpx.MockTransport(Recorder()), base_url="http://llama")
    cli = LlamaSlotClient(_cfg(tmp_path), client=http)
    await cli.aclose()
    assert http.is_closed is False
    await http.aclose()

    owned = LlamaSlotClient(_cfg(tmp_path))
    await owned.aclose()
    assert owned._client.is_closed is True
