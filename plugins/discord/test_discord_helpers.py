"""Unit tests for pure helper functions in plugins/discord (no Discord/network)."""

from __future__ import annotations

import asyncio
import importlib.util
import os
import pathlib
import sys
import tempfile
import unittest
from collections import deque
from typing import Any

PLUGIN_DIR = pathlib.Path(__file__).resolve().parent


def _load_module(name: str, filename: str):
    path = PLUGIN_DIR / filename
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sara_bot = _load_module("sara_bot_under_test", "sara_bot.py")
lore_bot = _load_module("lore_bot_under_test", "lore_bot.py")


class TestSaraHelpers(unittest.TestCase):
    def test_strip_bot_mention(self) -> None:
        self.assertEqual(sara_bot.strip_bot_mention("<@123> hello  world", 123), "hello world")
        self.assertEqual(sara_bot.strip_bot_mention("hi <@!123> there", 123), "hi there")
        self.assertEqual(sara_bot.strip_bot_mention("<@123>", 123), "")

    def test_parse_id_tuple(self) -> None:
        self.assertEqual(sara_bot.parse_id_tuple(""), ())
        self.assertEqual(sara_bot.parse_id_tuple(" 100 , 200, 100 "), (100, 200))
        with self.assertRaises(ValueError):
            sara_bot.parse_id_tuple("100,not-an-id")

    def test_build_messages_payload_includes_lore_history(self) -> None:
        history = deque(
            [
                {"role": "user", "content": "Alice: hi"},
                {"role": "assistant", "content": "hello!"},
                {"role": "user", "content": "Lore: cited fact"},
            ]
        )
        payload = sara_bot.build_messages_payload(history, "what did Lore say?")
        self.assertEqual(len(payload), 4)
        self.assertEqual(payload[2], {"role": "user", "content": "Lore: cited fact"})
        self.assertEqual(payload[-1], {"role": "user", "content": "what did Lore say?"})

    def test_decide_sara_action_routing(self) -> None:
        common = dict(
            allowed_channel_ids=(10, 20),
            bot_id=100,
            lore_bot_id=200,
            allowed_bot_ids=(300,),
            mention_only=True,
        )
        # Wrong channel -> ignore
        self.assertEqual(
            sara_bot.decide_sara_action(channel_id=99, author_id=1, author_is_bot=False, mention_ids={100}, content="<@100> hi", **common),
            "ignore",
        )
        # Self -> ignore
        self.assertEqual(
            sara_bot.decide_sara_action(channel_id=10, author_id=100, author_is_bot=True, mention_ids=set(), content="self", **common),
            "ignore",
        )
        # Lore message -> record_lore (never reply)
        self.assertEqual(
            sara_bot.decide_sara_action(
                channel_id=10, author_id=200, author_is_bot=True, mention_ids={100}, content="<@100> answer", **common
            ),
            "record_lore",
        )
        # Unknown bot -> ignore
        self.assertEqual(
            sara_bot.decide_sara_action(channel_id=10, author_id=999, author_is_bot=True, mention_ids={100}, content="<@100> hi", **common),
            "ignore",
        )
        # Allowed peer bot mentioning Sara -> reply
        self.assertEqual(
            sara_bot.decide_sara_action(channel_id=10, author_id=300, author_is_bot=True, mention_ids={100}, content="<@100> hi", **common),
            "reply",
        )
        # Mentioning Lore only -> ignore
        self.assertEqual(
            sara_bot.decide_sara_action(
                channel_id=10, author_id=1, author_is_bot=False, mention_ids={200}, content="<@200> lookup", **common
            ),
            "ignore",
        )
        # Co-mentioning Lore and Sara -> reply
        self.assertEqual(
            sara_bot.decide_sara_action(
                channel_id=10,
                author_id=1,
                author_is_bot=False,
                mention_ids={100, 200},
                content="<@100> <@200> both",
                **common,
            ),
            "reply",
        )
        # Mention-only without mention -> ignore
        self.assertEqual(
            sara_bot.decide_sara_action(channel_id=10, author_id=1, author_is_bot=False, mention_ids=set(), content="hello", **common),
            "ignore",
        )
        # Non-mention-only without mention -> reply
        common_open = dict(common, mention_only=False)
        self.assertEqual(
            sara_bot.decide_sara_action(channel_id=10, author_id=1, author_is_bot=False, mention_ids=set(), content="hello", **common_open),
            "reply",
        )

    def test_decide_sara_action_thread_support(self) -> None:
        common = dict(allowed_channel_ids=(10, 20), bot_id=100, lore_bot_id=200, allowed_bot_ids=(300,))
        thread = dict(is_thread=True, parent_channel_id=10, thread_support=True)
        # Mention inside a thread under an allowed parent -> reply
        self.assertEqual(
            sara_bot.decide_sara_action(
                channel_id=555, author_id=1, author_is_bot=False, mention_ids={100}, content="<@100> hi", **common, **thread
            ),
            "reply",
        )
        # No mention/reply inside a thread -> ignore, even when not mention-only
        self.assertEqual(
            sara_bot.decide_sara_action(
                channel_id=555, author_id=1, author_is_bot=False, mention_ids=set(), content="hi", mention_only=False, **common, **thread
            ),
            "ignore",
        )
        # Reply to Sara inside a thread -> reply without a mention
        self.assertEqual(
            sara_bot.decide_sara_action(
                channel_id=555,
                author_id=1,
                author_is_bot=False,
                mention_ids=set(),
                content="thanks",
                replied_to_sara=True,
                **common,
                **thread,
            ),
            "reply",
        )
        # Thread under a disallowed parent -> ignore even when mentioned
        self.assertEqual(
            sara_bot.decide_sara_action(
                channel_id=555,
                author_id=1,
                author_is_bot=False,
                mention_ids={100},
                content="<@100> hi",
                **common,
                is_thread=True,
                parent_channel_id=99,
                thread_support=True,
            ),
            "ignore",
        )
        # Thread support off -> thread under an allowed parent is still ignored
        self.assertEqual(
            sara_bot.decide_sara_action(
                channel_id=555,
                author_id=1,
                author_is_bot=False,
                mention_ids={100},
                content="<@100> hi",
                **common,
                is_thread=True,
                parent_channel_id=10,
                thread_support=False,
            ),
            "ignore",
        )
        # Lore posting inside an allowed thread is recorded, not answered
        self.assertEqual(
            sara_bot.decide_sara_action(
                channel_id=555, author_id=200, author_is_bot=True, mention_ids=set(), content="fact", **common, **thread
            ),
            "record_lore",
        )

    def test_decide_sara_action_reply_trigger(self) -> None:
        common = dict(allowed_channel_ids=(10, 20), bot_id=100, lore_bot_id=200, allowed_bot_ids=(300,), mention_only=True)
        # Reply to Sara satisfies mention-only routing
        self.assertEqual(
            sara_bot.decide_sara_action(
                channel_id=10, author_id=1, author_is_bot=False, mention_ids=set(), content="thanks", replied_to_sara=True, **common
            ),
            "reply",
        )
        # Mentioning Lore while replying to Sara still replies (Sara is addressed)
        self.assertEqual(
            sara_bot.decide_sara_action(
                channel_id=10,
                author_id=1,
                author_is_bot=False,
                mention_ids={200},
                content="<@200> see above",
                replied_to_sara=True,
                **common,
            ),
            "reply",
        )
        # Reply flag alone does not open a disallowed channel or unknown bots
        self.assertEqual(
            sara_bot.decide_sara_action(
                channel_id=99, author_id=1, author_is_bot=False, mention_ids=set(), content="thanks", replied_to_sara=True, **common
            ),
            "ignore",
        )
        self.assertEqual(
            sara_bot.decide_sara_action(
                channel_id=10, author_id=999, author_is_bot=True, mention_ids=set(), content="thanks", replied_to_sara=True, **common
            ),
            "ignore",
        )

    def test_load_config_thread_and_reply_defaults(self) -> None:
        cfg = sara_bot.load_config({})
        self.assertFalse(cfg["thread_support"])
        self.assertFalse(cfg["reply_trigger"])
        cfg_on = sara_bot.load_config({"SARA_THREAD_SUPPORT": "1", "SARA_REPLY_TRIGGER": "true"})
        self.assertTrue(cfg_on["thread_support"])
        self.assertTrue(cfg_on["reply_trigger"])

    def test_send_reply_chunks_reply_first_then_send_with_fallback(self) -> None:
        sent: list[str] = []
        replies: list[tuple[str, bool]] = []

        class FakeChannel:
            async def send(self, text: str) -> None:
                sent.append(text)

        class FakeMessage:
            channel = FakeChannel()

            async def reply(self, text: str, mention_author: bool = True) -> None:
                replies.append((text, mention_author))

        long_text = "x" * 2000
        asyncio.run(sara_bot.send_reply_chunks(FakeMessage(), long_text, use_reply=True))
        self.assertEqual(replies, [("x" * 1900, False)])
        self.assertEqual(sent, ["x" * 100])

        sent.clear()
        asyncio.run(sara_bot.send_reply_chunks(FakeMessage(), "hello", use_reply=False))
        self.assertEqual(sent, ["hello"])
        self.assertEqual(len(replies), 1)

        class FailingReplyMessage(FakeMessage):
            async def reply(self, text: str, mention_author: bool = True) -> None:
                raise RuntimeError("reply unavailable")

        sent.clear()
        asyncio.run(sara_bot.send_reply_chunks(FailingReplyMessage(), "fallback", use_reply=True))
        self.assertEqual(sent, ["fallback"])

    def test_resolve_referenced_message_cached_and_missing(self) -> None:
        class Author:
            id = 100

        class Referenced:
            author = Author()

        class Reference:
            resolved = Referenced()
            message_id = 42
            channel_id = 10

        class Message:
            reference = Reference()
            channel = object()

        resolved = asyncio.run(sara_bot.resolve_referenced_message(Message()))
        self.assertEqual(resolved.author.id, 100)

        class NoReference:
            reference = None
            channel = object()

        self.assertIsNone(asyncio.run(sara_bot.resolve_referenced_message(NoReference())))

    def test_load_config_uses_env_and_defaults(self) -> None:
        cfg = sara_bot.load_config(
            {
                "SARA_CHANNEL_IDS": "11,22",
                "SARA_LORE_BOT_ID": "33",
                "SARA_ALLOWED_BOT_IDS": "44",
                "SARA_REQUEST_TIMEOUT_SECONDS": "180",
                "SARA_MENTION_ONLY": "1",
            }
        )
        self.assertEqual(cfg["channel_ids"], (11, 22))
        self.assertEqual(cfg["lore_bot_id"], 33)
        self.assertEqual(cfg["allowed_bot_ids"], (44,))
        self.assertEqual(cfg["timeout_seconds"], 180)
        self.assertTrue(cfg["mention_only"])
        self.assertEqual(cfg["api_url"], "http://localhost:8090/v1/chat/completions")
        self.assertEqual(cfg["model_name"], "gemma-4-e4b-cag-bot")

    def test_split_discord_message(self) -> None:
        self.assertEqual(sara_bot.split_discord_message(""), [])
        self.assertEqual(sara_bot.split_discord_message("abcdef", limit=4), ["abcd", "ef"])

    def test_load_api_key_optional_when_missing(self) -> None:
        prev = os.environ.pop("ICAG_API_KEY", None)
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                missing = str(pathlib.Path(tmpdir) / "nonexistent-key.txt")
                self.assertIsNone(sara_bot.load_api_key(missing))
        finally:
            if prev is not None:
                os.environ["ICAG_API_KEY"] = prev

    def test_cap_lore_record_trims_to_300_chars(self) -> None:
        short = "hello world"
        self.assertEqual(sara_bot.cap_lore_record(short), short)
        long_text = "A" * 1200
        capped = sara_bot.cap_lore_record(long_text)
        self.assertEqual(len(capped), 300)
        self.assertTrue(capped.endswith("…"))
        self.assertEqual(sara_bot.cap_lore_record("   "), "")

    def test_load_config_includes_history_budgets(self) -> None:
        cfg = sara_bot.load_config(
            {
                "SARA_CHANNEL_IDS": "11",
                "SARA_HISTORY_MAX_CHARS": "2000",
                "SARA_HISTORY_MAX_TOKENS": "1200",
                "SARA_LORE_RECORD_MAX_CHARS": "250",
            }
        )
        self.assertEqual(cfg["history_max_chars"], 2000)
        self.assertEqual(cfg["history_max_tokens"], 1200)
        self.assertEqual(cfg["lore_record_max_chars"], 250)

    def test_estimate_tokens_mixed_text(self) -> None:
        self.assertEqual(sara_bot.estimate_tokens(""), 0)
        self.assertGreater(sara_bot.estimate_tokens("こんにちは世界"), sara_bot.estimate_tokens("hello!"))

    def test_trim_history_to_budget_drops_oldest(self) -> None:
        history = [
            {"role": "user", "content": "Lore: " + "あ" * 300},
            {"role": "user", "content": "Lore: " + "い" * 300},
            {"role": "user", "content": "Alice: recent"},
            {"role": "assistant", "content": "Sara: hi!"},
        ]
        trimmed = sara_bot.trim_history_to_budget(history, max_chars=400, max_tokens=1500, current_content="now")
        self.assertEqual(trimmed, history[-3:])

        trimmed_tok = sara_bot.trim_history_to_budget(history, max_chars=5000, max_tokens=60, current_content="now")
        self.assertEqual(trimmed_tok, history[-2:])

        self.assertEqual(
            sara_bot.trim_history_to_budget(history, max_chars=0, max_tokens=100, current_content="now"),
            [],
        )

    def test_build_messages_payload_caps_total_history(self) -> None:
        history = [{"role": "user", "content": f"Lore: {i}-" + "あ" * 790} for i in range(12)]
        payload = sara_bot.build_messages_payload(history, "KVキャッシュとは？")
        self.assertLess(len(payload) - 1, len(history))
        self.assertEqual(payload[-1], {"role": "user", "content": "KVキャッシュとは？"})
        history_chars = sum(len(m["content"]) for m in payload[:-1])
        self.assertLessEqual(history_chars, sara_bot.DEFAULT_HISTORY_MAX_CHARS)

    def test_is_context_overflow_error(self) -> None:
        self.assertTrue(sara_bot.is_context_overflow_error(400, "bad request"))
        self.assertTrue(
            sara_bot.is_context_overflow_error(
                502,
                '{"error":{"message":"Upstream llama-server request failed: Client error \'400 Bad Request\'"}}',
            )
        )
        self.assertTrue(
            sara_bot.is_context_overflow_error(
                502,
                "request (4986 tokens) exceeds the available context size (4096 tokens)",
            )
        )
        self.assertFalse(sara_bot.is_context_overflow_error(502, "bad gateway connection refused"))
        self.assertFalse(sara_bot.is_context_overflow_error(500, "internal server error"))
        self.assertFalse(sara_bot.is_context_overflow_error(401, "unauthorized"))

    def test_next_trimmed_history(self) -> None:
        items = [{"role": "user", "content": f"m{i}"} for i in range(5)]
        self.assertEqual(sara_bot.next_trimmed_history(items), items[-2:])
        self.assertEqual(sara_bot.next_trimmed_history(items[-1:]), [])
        self.assertEqual(sara_bot.next_trimmed_history([]), [])

    def test_post_with_context_retry_recovers_on_wrapped_400(self) -> None:
        seen_lens: list[int] = []

        async def fake_send(messages: list[dict[str, str]]) -> tuple[int, str, str | None]:
            seen_lens.append(len(messages))
            if len(messages) > 3:
                return (
                    502,
                    "Upstream llama-server request failed: Client error '400 Bad Request'",
                    None,
                )
            return 200, "", "お返事できたよ！"

        history = [{"role": "user", "content": f"m{i}"} for i in range(6)]
        reply, is_error, used = asyncio.run(
            sara_bot.post_with_context_retry(
                fake_send,
                history,
                "質問です",
                max_chars=5000,
                max_tokens=5000,
            )
        )
        self.assertFalse(is_error)
        self.assertEqual(reply, "お返事できたよ！")
        self.assertEqual(seen_lens, [7, 4, 2])
        self.assertEqual(len(used), 1)

    def test_post_with_context_retry_does_not_retry_non_overflow(self) -> None:
        calls = 0

        async def fake_send(messages: list[dict[str, str]]) -> tuple[int, str, str | None]:
            nonlocal calls
            calls += 1
            return 500, "internal error", None

        history = [{"role": "user", "content": f"m{i}"} for i in range(4)]
        reply, is_error, _used = asyncio.run(sara_bot.post_with_context_retry(fake_send, history, "質問です"))
        self.assertTrue(is_error)
        self.assertEqual(reply, "[i-cag error: HTTP 500]")
        self.assertEqual(calls, 1)


class TestLoreHelpers(unittest.TestCase):
    def test_strip_bot_mention(self) -> None:
        self.assertEqual(lore_bot.strip_bot_mention("<@!555> lookup doc", 555), "lookup doc")

    def test_is_greeting(self) -> None:
        self.assertTrue(lore_bot.is_greeting("こんにちは"))
        self.assertTrue(lore_bot.is_greeting("Hello there!"))
        self.assertFalse(lore_bot.is_greeting("資料を検索してください"))

    def test_should_lore_respond(self) -> None:
        kwargs = dict(bot_id=200, dedicated_channel_id=50, allowed_bot_ids=frozenset({300}))
        # Self -> False
        self.assertFalse(
            lore_bot.should_lore_respond(author_id=200, author_is_bot=True, channel_id=50, content="hi", mention_ids=set(), **kwargs)
        )
        # Disallowed bot -> False
        self.assertFalse(
            lore_bot.should_lore_respond(author_id=999, author_is_bot=True, channel_id=50, content="<@200> hi", mention_ids={200}, **kwargs)
        )
        # Allowed bot in dedicated channel -> True
        self.assertTrue(
            lore_bot.should_lore_respond(author_id=300, author_is_bot=True, channel_id=50, content="question", mention_ids=set(), **kwargs)
        )
        # Human outside dedicated channel without mention -> False
        self.assertFalse(
            lore_bot.should_lore_respond(author_id=1, author_is_bot=False, channel_id=99, content="question", mention_ids=set(), **kwargs)
        )
        # Human outside dedicated channel with mention -> True
        self.assertTrue(
            lore_bot.should_lore_respond(
                author_id=1, author_is_bot=False, channel_id=99, content="<@200> question", mention_ids={200}, **kwargs
            )
        )

    def test_split_discord_message(self) -> None:
        self.assertEqual(lore_bot.split_discord_message(""), [])
        self.assertEqual(lore_bot.split_discord_message("abcdef", limit=4), ["abcd", "ef"])

    def test_sanitize_topic_token(self) -> None:
        self.assertEqual(lore_bot.sanitize_topic_token("my-topic_01"), "my-topic_01")
        self.assertEqual(lore_bot.sanitize_topic_token("../evil/path name"), "evil_path_name")
        self.assertEqual(lore_bot.sanitize_topic_token("///"), "topic")

    def test_load_config_shelf_manifest_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            shelf = pathlib.Path(tmpdir) / "example-shelf"
            cfg = lore_bot.load_config({"LORE_SHELF_DIR": str(shelf)})
            self.assertEqual(cfg["shelf_dir"], shelf)
            self.assertEqual(cfg["manifest_path"], shelf / "manifest.json")
            self.assertIsNone(cfg["dedicated_channel_id"])
            self.assertIsNone(cfg["deep_kb_root"])
            self.assertEqual(cfg["deep_llama_slot"], 1)
            self.assertEqual(cfg["deep_max_steps"], 4)
            self.assertFalse(cfg["deep_post_per_step"])


class TestLoreDeepMode(unittest.TestCase):
    def _create_synthetic_kb_and_engine(self, tmpdir: str, *, with_deep_kb: bool = True, deep_mode: str = "react"):
        import json

        root = pathlib.Path(tmpdir)
        shelf = root / "shelf"
        shelf.mkdir()
        manifest = shelf / "manifest.json"
        manifest.write_text(json.dumps({"items": []}), encoding="utf-8")
        persona = root / "persona.txt"
        persona.write_text("あなたは司書です。", encoding="utf-8")
        delegate = root / "delegate.py"
        delegate.write_text(
            "def score_utterances(manifest, texts):\n"
            "    return {'results': [{'route': 'direct', 'selected_topic': None, "
            "'best_hybrid_score': 0.0, 'best_bm25_max': 0.0, 'best_emb_max': 0.0, "
            "'best_candidate': None, 'score_ms': 0.1}]}\n"
            "def extract_concept_ids(text):\n"
            "    return []\n",
            encoding="utf-8",
        )

        kb_root = None
        if with_deep_kb:
            kb_root = root / "okf-kb"
            concepts = kb_root / "concepts"
            concepts.mkdir(parents=True)
            (concepts / "kv-cache.md").write_text(
                "---\ntitle: KVキャッシュ\ndescription: attention key/value cache\ntags: [inference]\n---\n\n"
                "## 主張\nKVキャッシュを再利用するとprefillを削減できます。\n",
                encoding="utf-8",
            )

        cfg = lore_bot.load_config(
            {
                "LORE_SHELF_DIR": str(shelf),
                "LORE_MANIFEST_PATH": str(manifest),
                "LORE_DELEGATE_SCRIPT": str(delegate),
                "LORE_PERSONA_FILE": str(persona),
                "LORE_SLOT_LOCK_FILE": str(root / "slot0.lock"),
                "LORE_DEEP_KB_ROOT": str(kb_root) if kb_root else "",
                "LORE_DEEP_MODE": deep_mode,
                "LORE_DEEP_LLAMA_SLOT": "1",
                "LORE_DEEP_MAX_STEPS": "3",
                "LORE_DEEP_TRACE_FILE": str(root / "deep_trace.jsonl"),
            }
        )
        return lore_bot.LoreEngine(cfg), cfg

    def test_parse_deep_command_variants(self) -> None:
        self.assertEqual(lore_bot.parse_deep_command("普通の質問"), (False, "普通の質問", False))
        self.assertEqual(lore_bot.parse_deep_command("!deep KVキャッシュとは"), (True, "KVキャッシュとは", False))
        self.assertEqual(lore_bot.parse_deep_command("/DEEP   詳しく調べて"), (True, "詳しく調べて", False))
        self.assertEqual(lore_bot.parse_deep_command("!調査 Prefix Cache"), (True, "Prefix Cache", False))
        self.assertEqual(lore_bot.parse_deep_command("!deep --debug KVキャッシュ"), (True, "KVキャッシュ", True))
        self.assertEqual(lore_bot.parse_deep_command("!deep"), (True, "", False))
        self.assertEqual(lore_bot.parse_deep_command("!deep --debug"), (True, "", True))
        self.assertEqual(lore_bot.parse_deep_command("!deepest something"), (False, "!deepest something", False))

    def test_parse_map_command_variants(self) -> None:
        self.assertEqual(lore_bot.parse_map_command("普通の質問"), (False, "普通の質問"))
        self.assertEqual(lore_bot.parse_map_command("!map KVキャッシュとは"), (True, "KVキャッシュとは"))
        self.assertEqual(lore_bot.parse_map_command("/MAP   詳しく調べて"), (True, "詳しく調べて"))
        self.assertEqual(lore_bot.parse_map_command("！map Prefix Cache"), (True, "Prefix Cache"))
        self.assertEqual(lore_bot.parse_map_command("!関係 Prefix Cache"), (True, "Prefix Cache"))
        self.assertEqual(lore_bot.parse_map_command("!map"), (True, ""))
        self.assertEqual(lore_bot.parse_map_command("!mapper something"), (False, "!mapper something"))

    def test_load_config_deep_env_vars(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            kb = pathlib.Path(tmpdir) / "kb"
            trace = pathlib.Path(tmpdir) / "trace.jsonl"
            cfg = lore_bot.load_config(
                {
                    "LORE_DEEP_KB_ROOT": str(kb),
                    "LORE_DEEP_LLAMA_URL": "http://127.0.0.1:9999/",
                    "LORE_DEEP_LLAMA_SLOT": "0",
                    "LORE_DEEP_MAX_STEPS": "6",
                    "LORE_DEEP_ENABLE_THINKING": "1",
                    "LORE_DEEP_DEBUG": "true",
                    "LORE_DEEP_POST_PER_STEP": "yes",
                    "LORE_DEEP_TRACE_FILE": str(trace),
                }
            )
            self.assertEqual(cfg["deep_kb_root"], kb)
            self.assertEqual(cfg["deep_llama_url"], "http://127.0.0.1:9999")
            self.assertEqual(cfg["deep_llama_slot"], 0)
            self.assertEqual(cfg["deep_max_steps"], 6)
            self.assertTrue(cfg["deep_enable_thinking"])
            self.assertTrue(cfg["deep_debug"])
            self.assertTrue(cfg["deep_post_per_step"])
            self.assertEqual(cfg["deep_trace_file"], trace)

    def test_deep_display_session_edit_overflow_and_per_step(self) -> None:
        mods = lore_bot._load_react_agent_package()
        StepEvent = mods["react_agent.events"].StepEvent

        ev_start = StepEvent(kind="run_start", step=0, data={"max_steps": 3, "kb_concept_count": 10})
        ev_ta = StepEvent(
            kind="thought_action",
            step=1,
            data={"max_steps": 3, "thought": "まず検索する", "action": "search_kb", "action_input": {"query": "kv"}},
        )
        ev_obs = StepEvent(kind="observation", step=1, data={"summary": "1件ヒット (kv-cache)"})
        ev_final = StepEvent(
            kind="final_answer",
            step=1,
            data={"answer": "A" * 100, "citations": ["kv-cache"], "stop_reason": "completed", "total_steps": 1, "total_ms": 500.0},
        )

        # Edit-in-place mode (normal fit)
        session = lore_bot.DeepDisplaySession(post_per_step=False, debug=False, limit=1900)
        ops1 = session.consume_event(ev_start)
        ops2 = session.consume_event(ev_ta)
        ops3 = session.consume_event(ev_obs)
        ops4 = session.consume_event(ev_final)
        self.assertEqual(ops1[0]["op"], "edit_or_send")
        self.assertEqual(ops2[0]["op"], "edit_or_send")
        self.assertIn("まず検索する", ops2[0]["text"])
        self.assertEqual(ops3[0]["op"], "edit_or_send")
        self.assertEqual(ops4[0]["op"], "edit_or_send")
        self.assertIn("📝 回答:", ops4[0]["text"])

        # Edit-in-place mode (overflow sends final_answer separately)
        small = lore_bot.DeepDisplaySession(post_per_step=False, debug=False, limit=120)
        self.assertEqual(small.consume_event(ev_start)[0]["op"], "edit_or_send")
        overflow_ops = small.consume_event(ev_final)
        self.assertEqual(overflow_ops[0]["op"], "send")

        # Post-per-step mode always uses "send"
        per_step = lore_bot.DeepDisplaySession(post_per_step=True, debug=True, limit=1900)
        self.assertEqual(per_step.consume_event(ev_start)[0]["op"], "send")
        ta_dbg = per_step.consume_event(ev_ta)
        self.assertEqual(ta_dbg[0]["op"], "send")
        self.assertIn("[debug]", ta_dbg[0]["text"])

    def test_lore_engine_deep_query_end_to_end_and_normal_bypass(self) -> None:
        import json
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmpdir:
            engine, cfg = self._create_synthetic_kb_and_engine(tmpdir, with_deep_kb=True)

            # Normal message bypasses deep mode completely
            normal_res = engine.handle_query("資料にない質問です", "Alice", 1, 10, True)
            self.assertEqual(normal_res["mode"], "out_of_knowledge")

            # Empty !deep returns usage message
            empty_res = engine.handle_query("!deep", "Alice", 1, 10, True)
            self.assertEqual(empty_res["mode"], "deep_usage")

            mods = lore_bot._load_react_agent_package()
            llm_mod = mods["react_agent.llm"]

            canned = [
                json.dumps(
                    {"thought": "KVキャッシュを検索", "action": "search_kb", "action_input": {"query": "KVキャッシュ"}},
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "thought": "十分集まった",
                        "action": "final",
                        "action_input": {},
                        "final_answer": "KVキャッシュでprefillを削減できます (kv-cache)。",
                    },
                    ensure_ascii=False,
                ),
            ]

            class _FakeClient:
                def __init__(self, *args: object, **kwargs: object) -> None:
                    self.kwargs = kwargs

                def complete(self, messages: list[dict[str, object]], **kwargs: object) -> object:
                    return llm_mod.LLMResponse(content=canned.pop(0), elapsed_ms=10.0, prompt_n=50, predicted_n=20)

            progress_ops: list[dict[str, str]] = []
            with mock.patch.object(llm_mod, "LlamaHttpClient", _FakeClient):
                res = engine.handle_query(
                    "!deep --debug KVキャッシュについて",
                    "Alice",
                    1,
                    10,
                    True,
                    on_progress=progress_ops.append,
                )

            self.assertEqual(res["mode"], "deep_answer")
            self.assertTrue(res["progress_delivered"])
            self.assertIn("kv-cache", res["citations"])
            self.assertGreaterEqual(len(progress_ops), 4)
            self.assertTrue(all(op["op"] == "edit_or_send" for op in progress_ops))
            self.assertIn("[debug]", progress_ops[-1]["text"])
            self.assertIn("KVキャッシュでprefillを削減できます", progress_ops[-1]["text"])
            self.assertTrue(cfg["deep_trace_file"].is_file())

    def test_lore_engine_deep_not_configured(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            engine, _cfg = self._create_synthetic_kb_and_engine(tmpdir, with_deep_kb=False)
            res = engine.handle_query("!deep 何か調べて", "Alice", 1, 10, True)
            self.assertEqual(res["mode"], "deep_not_configured")
            self.assertFalse(res["progress_delivered"])

    def test_lore_engine_deep_map_compact_card_attachment_and_thread(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            engine, cfg = self._create_synthetic_kb_and_engine(tmpdir, with_deep_kb=True, deep_mode="map")
            res = engine.handle_query("!deep KVキャッシュ", "Alice", 1, 10, True)
            self.assertEqual(res["mode"], "deep_graph_map")
            self.assertFalse(res["progress_delivered"])
            self.assertLessEqual(len(res["reply"]), 1900)
            self.assertIn("reply_chunks", res)
            self.assertLessEqual(len(res["reply_chunks"]), 2)
            for rchunk in res["reply_chunks"]:
                self.assertLessEqual(len(rchunk), 1900)
            self.assertIn("kv-cache", res["reply"])
            self.assertIn("**🏷️ 分野（", res["reply"])
            self.assertIn("**📚 参照概念（", res["reply"])
            self.assertNotIn("📎", res["reply"])
            self.assertNotIn("⏱", res["reply"])
            self.assertIsNone(res["attachment"])
            self.assertEqual(res["thread_title"], "")
            self.assertEqual(res["thread_chunks"], [])
            self.assertTrue(cfg["deep_trace_file"].is_file())

    def test_lore_engine_deep_multi_kb_and_low_similarity_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            kb_ai = root / "kb-ai-research"
            kb_hea = root / "kb-lw-hea"
            (kb_ai / "concepts").mkdir(parents=True)
            (kb_hea / "concepts").mkdir(parents=True)
            (kb_ai / "concepts" / "kv-cache.md").write_text(
                "---\ntitle: KVキャッシュ\ndescription: TransformerのKey/Valueを再利用する機構。\n---\n\n## 主張\n主張。\n",
                encoding="utf-8",
            )
            (kb_hea / "concepts" / "lwhea-alloy.md").write_text(
                "---\ntitle: 軽量ハイエントロピー合金\ndescription: 比強度に優れるLW-HEA合金材料。\n---\n\n## 主張\n主張。\n",
                encoding="utf-8",
            )
            engine, _cfg = self._create_synthetic_kb_and_engine(tmpdir, with_deep_kb=True, deep_mode="map")
            engine.deep_kb_roots = [kb_ai, kb_hea]
            engine._deep_toolkits = None
            engine.deep_map_min_score = 0.5
            engine.deep_map_min_coverage = 0.5

            res_hea = engine.handle_query("!deep 軽量ハイエントロピー合金", "Alice", 1, 10, True)
            self.assertEqual(res_hea["mode"], "deep_graph_map")
            self.assertEqual(res_hea["kb"], "kb-lw-hea")
            self.assertIn("lwhea-alloy", res_hea["reply"])

            res_noise = engine.handle_query("!deep 美味しいカレーの軽量レシピ", "Alice", 1, 10, True)
            self.assertEqual(res_noise["mode"], "deep_graph_map")
            self.assertEqual(res_noise["stop_reason"], "below_threshold")
            self.assertIsNone(res_noise["kb"])
            self.assertEqual(res_noise["citations"], [])
            self.assertIsNone(res_noise["attachment"])
            self.assertEqual(res_noise["reply"], lore_bot.OUT_OF_KNOWLEDGE_REPLY)

    def test_lore_engine_map_command_top10_only_and_deep_has_no_relations(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            kb = root / "kb-test"
            concepts = kb / "concepts"
            concepts.mkdir(parents=True)
            links = "\n".join(f"- [node-{i:02d}](node-{i:02d}.md)" for i in range(15))
            (concepts / "center.md").write_text(
                "---\ntitle: Center Hub\ndescription: Center full description stays in deep card only.\ntags: [strand/core]\n---\n\n"
                f"## 主張\n主張。\n\n## 関連概念\n{links}\n",
                encoding="utf-8",
            )
            for i in range(15):
                (concepts / f"node-{i:02d}.md").write_text(
                    f"---\ntitle: Periph {i:02d}\ndescription: Secret detail {i:02d}.\ntags: [strand/other]\n---\n\n## 主張\n主張。\n",
                    encoding="utf-8",
                )
            engine, _cfg = self._create_synthetic_kb_and_engine(tmpdir, with_deep_kb=True, deep_mode="map")
            engine.deep_kb_roots = [kb]
            engine._deep_toolkits = None

            # !deep card has NO relation map section
            res_deep = engine.handle_query("!deep Center Hub", "Alice", 1, 10, True)
            self.assertEqual(res_deep["mode"], "deep_graph_map")
            self.assertIn("Center full description stays in deep card only.", res_deep["reply"])
            self.assertNotIn("**🔗 関係", res_deep["reply"])

            # !map returns Top 10 relations only, no center desc, no periphery, no attachment, no thread
            res_map = engine.handle_query("!map Center Hub", "Alice", 1, 10, True)
            self.assertEqual(res_map["mode"], "relation_map")
            self.assertEqual(res_map["stop_reason"], "relation_map")
            self.assertIn("**🔗 関係マップ:", res_map["reply"])
            self.assertIn("**🔗 関係（上位 10 / 15 ペア）**", res_map["reply"])
            self.assertIn("（ほか 5 ペア）", res_map["reply"])
            self.assertEqual(res_map["reply"].count("\n- Center Hub "), 10)
            self.assertNotIn("Center full description stays in deep card only.", res_map["reply"])
            self.assertNotIn("**🌐 周辺概念", res_map["reply"])
            self.assertIsNone(res_map["attachment"])
            self.assertEqual(res_map["thread_title"], "")
            self.assertEqual(res_map["thread_chunks"], [])

            # Empty !map returns usage
            res_empty = engine.handle_query("!map", "Alice", 1, 10, True)
            self.assertEqual(res_empty["mode"], "map_usage")

            # !map without configured KB returns not_configured
            engine.deep_kb_roots = []
            res_nokb = engine.handle_query("!map Center Hub", "Alice", 1, 10, True)
            self.assertEqual(res_nokb["mode"], "map_not_configured")

    def test_lore_engine_concepts_reply_only_and_footer(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            kb = root / "kb-test"
            concepts = kb / "concepts"
            concepts.mkdir(parents=True)
            (concepts / "center.md").write_text(
                "---\ntitle: Center Hub\ndescription: Hidden desc.\ntags: [strand/core]\n---\n\n"
                "## 主張\n主張。\n\n## 関連概念\n- [leaf-1](leaf-1.md)\n",
                encoding="utf-8",
            )
            (concepts / "leaf-1.md").write_text(
                "---\ntitle: Leaf One\ndescription: Hidden leaf.\n---\n\n## 主張\n主張。\n",
                encoding="utf-8",
            )
            engine, _cfg = self._create_synthetic_kb_and_engine(tmpdir, with_deep_kb=True, deep_mode="map")
            engine.deep_kb_roots = [kb]
            engine._deep_toolkits = None

            # parse_concepts_command
            self.assertEqual(lore_bot.parse_concepts_command("!concepts Center Hub"), (True, "Center Hub"))
            self.assertEqual(lore_bot.parse_concepts_command("!concept Center Hub"), (True, "Center Hub"))
            self.assertEqual(lore_bot.parse_concepts_command("/concepts Center Hub"), (True, "Center Hub"))
            self.assertEqual(lore_bot.parse_concepts_command("！概念 Center Hub"), (True, "Center Hub"))
            self.assertEqual(lore_bot.parse_concepts_command("!concepts"), (True, ""))
            self.assertEqual(lore_bot.parse_concepts_command("!conceptsmith"), (False, "!conceptsmith"))

            # !concepts + keyword returns concept names only
            r_con = engine.handle_query("!concepts Center Hub", "Alice", 1, 10, True)
            self.assertEqual(r_con["mode"], "concepts_list")
            self.assertIn("**📚 関連概念:", r_con["reply"])
            self.assertIn("Center Hub", r_con["reply"])
            self.assertIn("Leaf One", r_con["reply"])
            self.assertNotIn("Hidden desc.", r_con["reply"])
            self.assertNotIn("→", r_con["reply"])
            self.assertIsNone(r_con["attachment"])

            # Reply command-only applies to replied_query (with footer stripped safely)
            replied = "Center Hub" + lore_bot.COMMAND_HELP_FOOTER
            r_rep_con = engine.handle_query("!concepts", "Alice", 1, 10, True, replied_query=replied)
            self.assertEqual(r_rep_con["mode"], "concepts_list")
            self.assertIn("Center Hub", r_rep_con["reply"])

            r_rep_map = engine.handle_query("!map", "Alice", 1, 10, True, replied_query=replied)
            self.assertEqual(r_rep_map["mode"], "relation_map")

            r_rep_deep = engine.handle_query("!deep", "Alice", 1, 10, True, replied_query=replied)
            self.assertEqual(r_rep_deep["mode"], "deep_graph_map")

            # Empty !concepts without replied_query -> usage
            self.assertEqual(engine.handle_query("!concepts", "Alice", 1, 10, True)["mode"], "concepts_usage")

            # Command help footer stripped cleanly
            self.assertEqual(lore_bot.strip_command_footer("本文" + lore_bot.COMMAND_HELP_FOOTER), "本文")

            # normalize_replied_query strips leading view command prefix and footer
            self.assertEqual(lore_bot.normalize_replied_query("!deep Center Hub" + lore_bot.COMMAND_HELP_FOOTER), "Center Hub")
            self.assertEqual(lore_bot.normalize_replied_query("!map Center Hub"), "Center Hub")
            self.assertEqual(lore_bot.normalize_replied_query("!concepts Center Hub"), "Center Hub")
            self.assertEqual(lore_bot.normalize_replied_query("!deep --debug Center Hub"), "Center Hub")

            # Reply !map to a !deep command does not leak '!deep' into title
            r_cross = engine.handle_query("!map", "Alice", 1, 10, True, replied_query="!deep Center Hub")
            self.assertEqual(r_cross["mode"], "relation_map")
            self.assertNotIn("!deep", r_cross["reply"].splitlines()[0])

            # append_command_footer keeps footer intact under 1900 chars even when answer is long
            _full, chunks = lore_bot.append_command_footer("A" * 1880, limit=1900)
            self.assertTrue(all(len(c) <= 1900 for c in chunks))
            self.assertIn(lore_bot.COMMAND_HELP_FOOTER.strip(), chunks[-1])

            # !concepts without configured KB returns not_configured
            engine.deep_kb_roots = []
            self.assertEqual(engine.handle_query("!concepts Center Hub", "Alice", 1, 10, True)["mode"], "concepts_not_configured")

    def test_deepall_map_suffix_and_thread_top_query_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            kb = root / "kb-test"
            concepts = kb / "concepts"
            concepts.mkdir(parents=True)
            links = "\n".join(f"- [node-{i:02d}](node-{i:02d}.md)" for i in range(15))
            (concepts / "center.md").write_text(
                "---\ntitle: Center Hub\ndescription: Center full description.\ntags: [strand/s-core]\n---\n\n"
                f"## 主張\n主張。\n\n## 関連概念\n{links}\n",
                encoding="utf-8",
            )
            for i in range(15):
                (concepts / f"node-{i:02d}.md").write_text(
                    f"---\ntitle: Periph {i:02d}\ndescription: Secret detail {i:02d}.\ntags: [strand/s-{i:02d}]\n---\n\n## 主張\n主張。\n",
                    encoding="utf-8",
                )
            engine, _cfg = self._create_synthetic_kb_and_engine(tmpdir, with_deep_kb=True, deep_mode="map")
            engine.deep_kb_roots = [kb]
            engine._deep_toolkits = None

            # Parsers
            self.assertEqual(lore_bot.parse_deep_command_with_all("!deep Center Hub"), (True, "Center Hub", False, False))
            self.assertEqual(lore_bot.parse_deep_command_with_all("!deepall Center Hub"), (True, "Center Hub", False, True))
            self.assertEqual(lore_bot.parse_deep_command_with_all("!deepall --debug Center Hub"), (True, "Center Hub", True, True))
            self.assertEqual(lore_bot.parse_deep_command_with_all("!deeply Center Hub"), (False, "!deeply Center Hub", False, False))

            self.assertEqual(lore_bot.parse_map_command_with_limit("!map Center Hub"), (True, "Center Hub", 10))
            self.assertEqual(lore_bot.parse_map_command_with_limit("!map20 Center Hub"), (True, "Center Hub", 20))
            self.assertEqual(lore_bot.parse_map_command_with_limit("!map100 Center Hub"), (True, "Center Hub", 100))
            self.assertEqual(lore_bot.parse_map_command_with_limit("!mapall Center Hub"), (True, "Center Hub", None))
            self.assertEqual(lore_bot.parse_map_command_with_limit("!map0 Center Hub"), (True, "Center Hub", 10))
            self.assertEqual(lore_bot.parse_map_command_with_limit("!mapper Center Hub"), (False, "!mapper Center Hub", 10))

            # normalize_replied_query strips !deepall / !map20 / !mapall prefixes
            self.assertEqual(lore_bot.normalize_replied_query("!deepall Center Hub"), "Center Hub")
            self.assertEqual(lore_bot.normalize_replied_query("!map20 Center Hub"), "Center Hub")
            self.assertEqual(lore_bot.normalize_replied_query("!mapall Center Hub"), "Center Hub")

            # !deep has center, periphery Top10, fields Top10, refs Top10, nothing after (no attachment/thread/timer)
            r_deep = engine.handle_query("!deep Center Hub", "Alice", 1, 10, True)
            self.assertIn("**🌐 周辺概念（上位 10 / 15 件）**", r_deep["reply"])
            self.assertIn("**🏷️ 分野（上位 10 / 16 件", r_deep["reply"])
            self.assertIn("**📚 参照概念（上位 10 / 16 件）**", r_deep["reply"])
            self.assertNotIn("📎", r_deep["reply"])
            self.assertNotIn("⏱", r_deep["reply"])
            self.assertIsNone(r_deep["attachment"])
            self.assertEqual(r_deep["thread_title"], "")
            self.assertEqual(r_deep["thread_chunks"], [])

            # !deepall shows all periphery, fields, refs, nothing after
            r_deepall = engine.handle_query("!deepall Center Hub", "Alice", 1, 10, True)
            self.assertIn("**🌐 周辺概念（全 15 / 15 件）**", r_deepall["reply"])
            self.assertIn("Periph 14", r_deepall["reply"])
            self.assertNotIn("（ほか", r_deepall["reply"])
            self.assertNotIn("📎", r_deepall["reply"])
            self.assertNotIn("⏱", r_deepall["reply"])

            # !map20 / !mapall
            r_map20 = engine.handle_query("!map20 Center Hub", "Alice", 1, 10, True)
            self.assertIn("**🔗 関係（上位 15 / 15 ペア）**", r_map20["reply"])
            r_mapall = engine.handle_query("!mapall Center Hub", "Alice", 1, 10, True)
            self.assertIn("**🔗 関係（全 15 / 15 ペア）**", r_mapall["reply"])

            # Thread-top query fallback (command-only in thread)
            r_thread = engine.handle_query("!map", "Alice", 1, 10, True, thread_query="Center Hub")
            self.assertEqual(r_thread["mode"], "relation_map")
            self.assertIn("Center Hub", r_thread["reply"])

            # Explicit replied_query takes precedence over thread_query
            r_pref = engine.handle_query("!map", "Alice", 1, 10, True, replied_query="Center Hub", thread_query="nonexistent xyz")
            self.assertEqual(r_pref["mode"], "relation_map")
            self.assertIn("Center Hub", r_pref["reply"])

    def test_help_command(self) -> None:
        self.assertTrue(lore_bot.parse_help_command("!help"))
        self.assertTrue(lore_bot.parse_help_command("/help"))
        self.assertTrue(lore_bot.parse_help_command("！help"))
        self.assertTrue(lore_bot.parse_help_command("!ヘルプ"))
        self.assertTrue(lore_bot.parse_help_command("！ヘルプ"))
        self.assertTrue(lore_bot.parse_help_command("  !HELP  "))
        self.assertFalse(lore_bot.parse_help_command("!helper"))
        self.assertFalse(lore_bot.parse_help_command("!help something"))

        with tempfile.TemporaryDirectory() as tmpdir:
            engine, _cfg = self._create_synthetic_kb_and_engine(tmpdir, with_deep_kb=False)
            r = engine.handle_query("!help", "Alice", 1, 10, True)
            self.assertEqual(r["mode"], "help")
            self.assertLessEqual(len(r["reply"]), 1900)
            self.assertEqual(len(r["reply_chunks"]), 1)
            self.assertIsNone(r["attachment"])
            self.assertEqual(r["thread_chunks"], [])
            for token in ("!deep", "!deepall", "!map", "!map20", "!mapall", "!concepts", "!help", "返信", "スレッド先頭", "使用例"):
                self.assertIn(token, r["reply"])


class TestLoreDirectShelfIntegration(unittest.TestCase):
    """Tests for lore_bot path containment and opt-in direct knowledge-shelf integration."""

    def test_ask_librarian_standalone_rejects_path_traversal_before_docker(self) -> None:
        import types
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            shelf = root / "shelf"
            shelf.mkdir()
            outside = root / "outside.bin"
            outside.write_bytes(b"SECRET")
            (shelf / "ok.bin").write_bytes(b"OK")
            (shelf / "ok.txt").write_text("excerpt", encoding="utf-8")
            (shelf / "link.bin").symlink_to(outside)
            (shelf / "link.txt").symlink_to(outside)

            fake_delegate = types.SimpleNamespace(LIBRARIAN_INNER_SCRIPT="")
            bad_items = [
                {"topic": "agents", "snapshot_file": "../outside.bin", "excerpt_file": "ok.txt"},
                {"topic": "agents", "snapshot_file": "/etc/passwd", "excerpt_file": "ok.txt"},
                {"topic": "agents", "snapshot_file": "link.bin", "excerpt_file": "ok.txt"},
                {"topic": "agents", "snapshot_file": "ok.bin", "excerpt_file": "../outside.bin"},
                {"topic": "agents", "snapshot_file": "ok.bin", "excerpt_file": "/etc/passwd"},
                {"topic": "agents", "snapshot_file": "ok.bin", "excerpt_file": "link.txt"},
            ]
            with mock.patch.object(lore_bot, "_resolve_docker_bin", side_effect=AssertionError("docker must not be called")):
                for item in bad_items:
                    with self.subTest(item=item):
                        with self.assertRaises(ValueError):
                            lore_bot.ask_librarian_standalone(
                                fake_delegate,
                                item,
                                "q?",
                                "persona",
                                shelf_dir=shelf,
                                gateway_container="cag",
                                gateway_snapshot_dir="/snapshots",
                                max_tokens=100,
                            )

    def test_load_config_direct_shelf_options_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            snap_dir = root / "snapshots"
            contract = root / "contract.txt"
            cfg = lore_bot.load_config(
                {
                    "LORE_LLAMA_URL": "http://127.0.0.1:8086/",
                    "LORE_SNAPSHOT_DIR": str(snap_dir),
                    "LORE_CONTRACT_FILE": str(contract),
                    "LORE_STAGING_MODE": "persistent",
                    "LORE_SHELF_SLOT": "2",
                    "LORE_SHELF_DEDICATED_SLOT": "1",
                }
            )
            self.assertEqual(cfg["llama_url"], "http://127.0.0.1:8086")
            self.assertEqual(cfg["snapshot_dir"], snap_dir)
            self.assertEqual(cfg["contract_file"], contract)
            self.assertEqual(cfg["staging_mode"], "persistent")
            self.assertEqual(cfg["shelf_slot"], 2)
            self.assertTrue(cfg["shelf_dedicated_slot"])

            with self.assertRaises(ValueError):
                lore_bot.load_config({"LORE_SHELF_SLOT": "0", "LORE_SHELF_DEDICATED_SLOT": "1"})

            with self.assertRaises(ValueError):
                lore_bot.load_config({"LORE_STAGING_MODE": "bogus"})

    def test_lore_engine_direct_shelf_delegation_shared_and_dedicated(self) -> None:
        import json
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            shelf_dir = root / "shelf"
            snap_dir = root / "snapshots"
            shelf_dir.mkdir()
            snap_dir.mkdir()
            (shelf_dir / "shelf_agents.bin").write_bytes(b"SNAP")
            (shelf_dir / "agents.txt").write_text("excerpt", encoding="utf-8")
            manifest = shelf_dir / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "items": [
                            {
                                "topic": "agents",
                                "snapshot_file": "shelf_agents.bin",
                                "excerpt_file": "agents.txt",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            persona = root / "persona.txt"
            persona.write_text("司書です。", encoding="utf-8")
            contract = root / "contract.txt"
            contract.write_text("出典を明記。", encoding="utf-8")
            delegate = root / "delegate.py"
            delegate.write_text(
                "def score_utterances(manifest, texts):\n"
                "    return {'results': [{'route': 'delegate', 'selected_topic': 'agents', "
                "'best_hybrid_score': 0.9, 'best_bm25_max': 15.0, 'best_emb_max': 0.9, "
                "'best_candidate': 'agents', 'score_ms': 0.1}]}\n"
                "def extract_concept_ids(text):\n"
                "    return ['agent-memory']\n",
                encoding="utf-8",
            )

            mods = lore_bot._load_knowledge_shelf_package()
            shelf_mod = mods["knowledge_shelf.shelf"]
            fake_result = {
                "topic": "agents",
                "answer": "記憶機構です (agent-memory)。",
                "restore_ms": 4.2,
                "cache_n": 200,
                "gen_s": 0.1,
                "total_s": 0.11,
                "slot_erased": True,
                "temp_snap_deleted": False,
                "stage_mode": "hardlink",
                "restore_skipped": False,
            }

            # Case 1: slot=0 shared -> erase_after=True, skip_restore_if_loaded=False, uses flock.
            lock_file_0 = root / "slot0.lock"
            cfg_shared = lore_bot.load_config(
                {
                    "LORE_SHELF_DIR": str(shelf_dir),
                    "LORE_MANIFEST_PATH": str(manifest),
                    "LORE_DELEGATE_SCRIPT": str(delegate),
                    "LORE_PERSONA_FILE": str(persona),
                    "LORE_CONTRACT_FILE": str(contract),
                    "LORE_SLOT_LOCK_FILE": str(lock_file_0),
                    "LORE_LLAMA_URL": "http://127.0.0.1:8086",
                    "LORE_SNAPSHOT_DIR": str(snap_dir),
                    "LORE_STAGING_MODE": "persistent",
                    "LORE_SHELF_SLOT": "0",
                }
            )
            engine_shared = lore_bot.LoreEngine(cfg_shared)
            with (
                mock.patch.object(shelf_mod, "restore_and_query", return_value=fake_result) as spy_rq,
                mock.patch.object(lore_bot, "ask_librarian_standalone", side_effect=AssertionError("docker path must not run")),
            ):
                res0 = engine_shared.handle_query("エージェント記憶について", "Alice", 1, 10, True)
            self.assertEqual(res0["mode"], "shelf_answer")
            self.assertEqual(res0["topic"], "agents")
            self.assertEqual(res0["citations"], ["agent-memory"])
            self.assertTrue(lock_file_0.exists())
            kwargs0 = spy_rq.call_args.kwargs
            self.assertEqual(kwargs0["slot"], 0)
            self.assertEqual(kwargs0["staging_mode"], "persistent")
            self.assertTrue(kwargs0["erase_after"])
            self.assertFalse(kwargs0["skip_restore_if_loaded"])
            self.assertEqual(spy_rq.call_args.args[3], "出典を明記。")

            # Case 2: slot=2 dedicated -> erase_after=False, skip_restore_if_loaded=True, skips slot0 flock.
            lock_file_2 = root / "slot0_unused.lock"
            cfg_ded = lore_bot.load_config(
                {
                    "LORE_SHELF_DIR": str(shelf_dir),
                    "LORE_MANIFEST_PATH": str(manifest),
                    "LORE_DELEGATE_SCRIPT": str(delegate),
                    "LORE_PERSONA_FILE": str(persona),
                    "LORE_CONTRACT_FILE": str(contract),
                    "LORE_SLOT_LOCK_FILE": str(lock_file_2),
                    "LORE_LLAMA_URL": "http://127.0.0.1:8086",
                    "LORE_SNAPSHOT_DIR": str(snap_dir),
                    "LORE_SHELF_SLOT": "2",
                    "LORE_SHELF_DEDICATED_SLOT": "1",
                }
            )
            engine_ded = lore_bot.LoreEngine(cfg_ded)
            with (
                mock.patch.object(shelf_mod, "restore_and_query", return_value=dict(fake_result, slot_erased=False)) as spy_rq2,
                mock.patch.object(lore_bot, "ask_librarian_standalone", side_effect=AssertionError("docker path must not run")),
            ):
                res2 = engine_ded.handle_query("エージェント記憶について", "Alice", 1, 10, True)
            self.assertEqual(res2["mode"], "shelf_answer")
            self.assertFalse(lock_file_2.exists())
            kwargs2 = spy_rq2.call_args.kwargs
            self.assertEqual(kwargs2["slot"], 2)
            self.assertFalse(kwargs2["erase_after"])
            self.assertTrue(kwargs2["skip_restore_if_loaded"])


class TestLoreCognitiveCircuitWiring(unittest.TestCase):
    """End-to-end wiring tests for Wait Switch, staleness, escalation, and failures.jsonl in LoreEngine."""

    def _setup_env(
        self,
        root: pathlib.Path,
        *,
        manifest_item: dict[str, Any] | None = None,
        extra_env: dict[str, str] | None = None,
        kb_concepts: dict[str, str] | None = None,
    ) -> tuple[lore_bot.LoreEngine, dict[str, Any], Any]:
        import json

        shelf_dir = root / "shelf"
        snap_dir = root / "snapshots"
        shelf_dir.mkdir(exist_ok=True)
        snap_dir.mkdir(exist_ok=True)
        (shelf_dir / "shelf_agents.bin").write_bytes(b"SNAP")
        (shelf_dir / "agents.txt").write_text("excerpt", encoding="utf-8")
        item = manifest_item or {
            "topic": "agents",
            "snapshot_file": "shelf_agents.bin",
            "excerpt_file": "agents.txt",
            "kb_version": "kb-v1",
            "baked_at": "2027-01-02T00:00:00+00:00",
        }
        manifest = shelf_dir / "manifest.json"
        manifest.write_text(json.dumps({"items": [item]}), encoding="utf-8")
        persona = root / "persona.txt"
        persona.write_text("司書です。", encoding="utf-8")
        contract = root / "contract.txt"
        contract.write_text("出典を明記。", encoding="utf-8")
        delegate = root / "delegate.py"
        delegate.write_text(
            "def score_utterances(manifest, texts):\n"
            "    return {'results': [{'route': 'delegate', 'selected_topic': 'agents', "
            "'best_hybrid_score': 0.9, 'best_bm25_max': 15.0, 'best_emb_max': 0.9, "
            "'best_candidate': 'agents', 'score_ms': 0.1}]}\n"
            "def extract_concept_ids(text):\n"
            "    return ['alloy-main']\n",
            encoding="utf-8",
        )
        env: dict[str, str] = {
            "LORE_SHELF_DIR": str(shelf_dir),
            "LORE_MANIFEST_PATH": str(manifest),
            "LORE_DELEGATE_SCRIPT": str(delegate),
            "LORE_PERSONA_FILE": str(persona),
            "LORE_CONTRACT_FILE": str(contract),
            "LORE_SLOT_LOCK_FILE": str(root / "slot0.lock"),
            "LORE_LLAMA_URL": "http://127.0.0.1:8086",
            "LORE_SNAPSHOT_DIR": str(snap_dir),
            "LORE_SHELF_SLOT": "0",
        }
        if kb_concepts:
            kb_dir = root / "kb-test"
            concepts_dir = kb_dir / "concepts"
            concepts_dir.mkdir(parents=True, exist_ok=True)
            for cid, text in kb_concepts.items():
                (concepts_dir / f"{cid}.md").write_text(text, encoding="utf-8")
            env["LORE_DEEP_KB_ROOT"] = str(kb_dir)
        if extra_env:
            env.update(extra_env)
        cfg = lore_bot.load_config(env)
        engine = lore_bot.LoreEngine(cfg)
        mods = lore_bot._load_knowledge_shelf_package()
        return engine, cfg, mods["knowledge_shelf.shelf"]

    def test_load_config_cognitive_env_defaults_and_overrides(self) -> None:
        cfg_default = lore_bot.load_config({})
        self.assertTrue(cfg_default["wait_switch_enabled"])
        self.assertIsNone(cfg_default["shelf_ttl_sec"])
        self.assertIsNone(cfg_default["expected_kb_version"])
        self.assertIsNone(cfg_default["failures_file"])

        cfg_set = lore_bot.load_config(
            {
                "LORE_WAIT_SWITCH": "0",
                "LORE_SHELF_TTL_SECONDS": "0",
                "LORE_EXPECTED_KB_VERSION": "kb-v9",
                "LORE_FAILURES_FILE": "~/logs/failures.jsonl",
            }
        )
        self.assertFalse(cfg_set["wait_switch_enabled"])
        self.assertEqual(cfg_set["shelf_ttl_sec"], 0.0)
        self.assertEqual(cfg_set["expected_kb_version"], "kb-v9")
        self.assertEqual(cfg_set["failures_file"], pathlib.Path("~/logs/failures.jsonl").expanduser())

    def test_reflex_clean_vs_wait_switch_escalations_and_disable(self) -> None:
        from unittest import mock

        fake_shelf_res = {
            "topic": "agents",
            "answer": "通常回答 (alloy-main)。",
            "restore_ms": 3.0,
            "cache_n": 100,
            "gen_s": 0.1,
            "total_s": 0.11,
            "slot_erased": True,
            "temp_snap_deleted": False,
            "stage_mode": "hardlink",
            "restore_skipped": False,
        }

        # 1. Clean query stays on reflex and forwards staleness args
        with tempfile.TemporaryDirectory() as tmpdir:
            engine, _cfg, shelf_mod = self._setup_env(
                pathlib.Path(tmpdir),
                extra_env={"LORE_EXPECTED_KB_VERSION": "kb-v1"},
            )
            with mock.patch.object(shelf_mod, "restore_and_query", return_value=fake_shelf_res) as spy_rq:
                res = engine.handle_query("合金の概要", "Alice", 1, 10, True)
            self.assertEqual(res["mode"], "shelf_answer")
            self.assertFalse(res["wait_switch"]["should_wait"])
            self.assertEqual(spy_rq.call_args.kwargs["expected_kb_version"], "kb-v1")

        # 2. Negation query escalates to deep_kb_roots without touching shelf
        with tempfile.TemporaryDirectory() as tmpdir:
            engine, _cfg, shelf_mod = self._setup_env(
                pathlib.Path(tmpdir),
                kb_concepts={
                    "alloy-main": (
                        "---\ntitle: Fe-Si-B-Nb-Cu Alloy\ndescription: Co-free soft magnetic alloy\n---\n## 主張\nFe-Si-B-Nb-Cu summary.\n"
                    )
                },
            )
            with (
                mock.patch.object(shelf_mod, "restore_and_query", side_effect=AssertionError("shelf must not run")),
                mock.patch.object(lore_bot, "ask_librarian_standalone", side_effect=AssertionError("docker must not run")),
            ):
                res = engine.handle_query("Coフリーの Fe-Si-B-Nb-Cu 合金は？", "Alice", 1, 10, True)
            self.assertEqual(res["mode"], "deep_graph_map")
            self.assertEqual(res["escalated_from"], "shelf")
            self.assertTrue(res["bypass_reflex"])
            self.assertIn("deterministic_calc_or_negation", res["wait_switch"]["reasons"])
            self.assertIn("Wait Switch", res["reply"])
            self.assertTrue(all(len(c) <= 1900 for c in res["reply_chunks"]))

        # 3. Stale shelf without deep_kb_roots returns thinking_required safely
        with tempfile.TemporaryDirectory() as tmpdir:
            engine, _cfg, shelf_mod = self._setup_env(
                pathlib.Path(tmpdir),
                manifest_item={
                    "topic": "agents",
                    "snapshot_file": "shelf_agents.bin",
                    "excerpt_file": "agents.txt",
                    "kb_version": "kb-old",
                    "baked_at": "2026-01-01T00:00:00+00:00",
                },
                extra_env={"LORE_EXPECTED_KB_VERSION": "kb-new"},
            )
            with mock.patch.object(shelf_mod, "restore_and_query", side_effect=AssertionError("must not restore stale shelf")):
                res = engine.handle_query("合金の概要", "Alice", 1, 10, True)
            self.assertEqual(res["mode"], "thinking_required")
            self.assertTrue(res["bypass_reflex"])
            self.assertIn("stale_shelf", res["wait_switch"]["reasons"])
            self.assertEqual(res["citations"], [])

        # 4. Live OKF x-okfkb-needs-reaudit escalates cleanly with deep_llama_slot=0 and deep_mode=react (no deadlock!)
        with tempfile.TemporaryDirectory() as tmpdir:
            engine, _cfg, shelf_mod = self._setup_env(
                pathlib.Path(tmpdir),
                extra_env={"LORE_DEEP_MODE": "react", "LORE_DEEP_LLAMA_SLOT": "0"},
                kb_concepts={
                    "alloy-main": (
                        "---\n"
                        "title: Alloy Main\n"
                        "description: Soft magnetic alloy details\n"
                        "x-okfkb-needs-reaudit:\n"
                        "  - parent: concepts/base.md\n"
                        "    reason: correction:spec\n"
                        '    at: "2027-01-01"\n'
                        "---\n"
                        "## 主張\nNeeds reaudit.\n"
                    )
                },
            )
            ra_mods = lore_bot._load_react_agent_package()
            llm_mod = ra_mods["react_agent.llm"]

            class _FakeClient:
                def __init__(self, **_kwargs: Any) -> None:
                    self.enable_thinking = False

                def complete(self, _messages: Any, **_kwargs: Any) -> Any:
                    return llm_mod.LLMResponse(
                        content='{"thought":"done","action":"final","action_input":{},"final_answer":"再監査確認 (alloy-main)。"}',
                        elapsed_ms=1.0,
                    )

            with (
                mock.patch.object(shelf_mod, "restore_and_query", side_effect=AssertionError("shelf must not run")),
                mock.patch.object(llm_mod, "LlamaHttpClient", _FakeClient),
            ):
                res = engine.handle_query("Alloy Main の詳細", "Alice", 1, 10, True)
            self.assertEqual(res["mode"], "deep_answer")
            self.assertEqual(res["escalated_from"], "shelf")
            self.assertTrue(res["bypass_reflex"])
            self.assertIn("reaudit_or_conflict", res["wait_switch"]["reasons"])

        # 5. LORE_WAIT_SWITCH=0 disables escalation
        with tempfile.TemporaryDirectory() as tmpdir:
            engine, _cfg, shelf_mod = self._setup_env(
                pathlib.Path(tmpdir),
                extra_env={"LORE_WAIT_SWITCH": "0"},
            )
            with mock.patch.object(shelf_mod, "restore_and_query", return_value=fake_shelf_res):
                res = engine.handle_query("Coフリーの合金は？", "Alice", 1, 10, True)
            self.assertEqual(res["mode"], "shelf_answer")
            self.assertFalse(res["wait_switch"]["should_wait"])

    def test_record_failure_helper(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            engine_unset, _cfg, _shelf = self._setup_env(root)
            with self.assertRaises(ValueError):
                engine_unset.record_failure(query="q", got="a", expected="b", cause="miss")

            log_path = root / "failures.jsonl"
            engine_set, _cfg2, _shelf2 = self._setup_env(root, extra_env={"LORE_FAILURES_FILE": str(log_path)})
            rec = engine_set.record_failure(query="Coフリー", got="reflex", expected="thinking", cause="trigger")
            self.assertEqual(rec["cause"], "trigger")
            self.assertTrue(log_path.exists())
            mods = lore_bot._load_knowledge_shelf_package()
            rows = mods["knowledge_shelf.failures"].load_failures(log_path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["query"], "Coフリー")


if __name__ == "__main__":
    unittest.main()


class TestLoreResidentUnification(unittest.TestCase):
    """Resident-only Lora features ported upstream as opt-in env config."""

    def test_build_thread_context_tail_caps(self) -> None:
        history = [{"speaker": f"U{i}", "content": "x" * 400} for i in range(10)]
        ctx = lore_bot.build_thread_context(history)
        lines = ctx.splitlines()
        self.assertLessEqual(len(lines), 6)
        self.assertLessEqual(len(ctx), 1500)
        self.assertIn("U9", ctx)
        self.assertEqual(lore_bot.build_thread_context(None), "")
        self.assertEqual(lore_bot.build_thread_context([]), "")

    def test_format_question_with_context(self) -> None:
        self.assertEqual(lore_bot.format_question_with_context("q", ""), "q")
        out = lore_bot.format_question_with_context("q", "A: hi")
        self.assertIn("【直近の会話】", out)
        self.assertTrue(out.endswith("q"))

    def test_qa_log_entry_and_append(self) -> None:
        entry = lore_bot.build_qa_log_entry(
            guild_id=1,
            channel_id=2,
            thread_id=3,
            question="q",
            route="delegate",
            kb="kb-a",
            topic="t",
            hybrid=0.5,
            citations=["c1"],
            reply="answer [c1]",
            latency_s=1.23456,
            ts="2027-01-02T00:00:00+09:00",
        )
        self.assertTrue(entry["answered"])
        self.assertEqual(entry["latency_s"], 1.235)
        unknown = lore_bot.build_qa_log_entry(
            guild_id=None,
            channel_id=None,
            thread_id=None,
            question="q",
            route="direct",
            kb=None,
            topic=None,
            hybrid=None,
            citations=["c1"],
            reply=lore_bot.OUT_OF_KNOWLEDGE_REPLY,
            latency_s=0.1,
        )
        self.assertFalse(unknown["answered"])
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "sub" / "qa.jsonl"
            lore_bot.append_qa_log(entry, path)
            lore_bot.append_qa_log(entry, None)  # disabled: no-op
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            self.assertIn('"route": "delegate"', lines[0])

    def test_should_lore_respond_reply_and_thread(self) -> None:
        base = dict(author_id=10, author_is_bot=False, bot_id=99, channel_id=5, content="hi", mention_ids=set())
        self.assertFalse(lore_bot.should_lore_respond(**base))
        self.assertTrue(lore_bot.should_lore_respond(**base, replied_to_bot=True))
        self.assertTrue(lore_bot.should_lore_respond(**base, in_lore_thread=True))
        bot_base = dict(base, author_is_bot=True)
        self.assertFalse(lore_bot.should_lore_respond(**bot_base, in_lore_thread=True))

    def test_load_config_resident_unification_envs(self) -> None:
        cfg = lore_bot.load_config(
            {
                "LORE_EXTRA_MANIFEST_PATHS": os.pathsep.join(["/opt/example/a/manifest.json", "/opt/example/b/manifest.json"]),
                "LORE_KB_SPECS_FILE": "/opt/example/kb_specs.json",
                "LORE_EXTRACT_PY": "/opt/example/extract.py",
                "LORE_EMBED_PYTHON": "/opt/example/venv/bin/python",
                "LORE_QA_LOG_FILE": "/opt/example/qa.jsonl",
                "LORE_DEEP_LLAMA_CONTAINER": "llama-box",
                "LORE_DEEP_LLAMA_PORT": "9000",
            }
        )
        self.assertEqual(len(cfg["extra_manifest_paths"]), 2)
        self.assertEqual(str(cfg["kb_specs_file"]), "/opt/example/kb_specs.json")
        self.assertEqual(str(cfg["qa_log_file"]), "/opt/example/qa.jsonl")
        self.assertEqual(cfg["deep_llama_container"], "llama-box")
        self.assertEqual(cfg["deep_llama_port"], 9000)
        self.assertFalse(cfg["deep_llama_url_explicit"])
        cfg2 = lore_bot.load_config({"LORE_DEEP_LLAMA_URL": "http://example:1"})
        self.assertTrue(cfg2["deep_llama_url_explicit"])
        self.assertEqual(cfg2["extra_manifest_paths"], [])
        self.assertIsNone(cfg2["qa_log_file"])

    def test_load_kb_specs_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "specs.json"
            path.write_text('[{"kb": "kb-a", "kb_dir": "/opt/example/a", "embed_cache": "/opt/example/a.json"}]', encoding="utf-8")
            specs = lore_bot.load_kb_specs(path)
            self.assertEqual(specs[0]["kb"], "kb-a")
            path.write_text('[{"kb": "kb-a"}]', encoding="utf-8")
            with self.assertRaises(ValueError):
                lore_bot.load_kb_specs(path)
            path.write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                lore_bot.load_kb_specs(path)

    def test_discover_llama_url_fallback(self) -> None:
        orig = lore_bot.subprocess.run

        class _Proc:
            returncode = 1
            stdout = ""
            stderr = "nope"

        lore_bot.subprocess.run = lambda *a, **k: _Proc()
        try:
            self.assertEqual(lore_bot._discover_llama_url("no-such-box", 8123), "http://127.0.0.1:8123")
        finally:
            lore_bot.subprocess.run = orig

    def test_worker_code_compiles_and_has_history_helpers(self) -> None:
        compile(lore_bot.CONTAINER_WORKER_CODE, "<lore_worker>", "exec")
        for name in ("fetch_thread_history", "is_lore_participating_thread", "should_trigger", "send_reply"):
            self.assertIn(f"def {name}", lore_bot.CONTAINER_WORKER_CODE)

    def test_engine_extra_manifest_and_multi_kb_scoring(self) -> None:
        import json
        import stat

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            shelf1 = root / "shelf"
            shelf1.mkdir()
            shelf2 = root / "shelf2"
            shelf2.mkdir()
            item1 = {"topic": "topic-a", "kb": "kb-a", "snapshot_file": "a.bin", "excerpt_file": "a.md"}
            item2 = {"topic": "topic-b", "kb": "kb-b", "snapshot_file": "b.bin", "excerpt_file": "b.md"}
            (shelf1 / "manifest.json").write_text(json.dumps({"items": [item1]}), encoding="utf-8")
            (shelf2 / "manifest.json").write_text(json.dumps({"items": [item2]}), encoding="utf-8")
            persona = root / "persona.txt"
            persona.write_text("司書", encoding="utf-8")
            delegate = root / "delegate.py"
            delegate.write_text(
                "ROUTE_SCORE_THRESHOLD = 0.5\nBM25_MIN_FOR_GATE = 1.0\nEMB_HIGH_OVERRIDE = 0.9\n"
                "def score_utterances(manifest, texts):\n    raise AssertionError('multi-kb path expected')\n"
                "def extract_concept_ids(text):\n    return []\n",
                encoding="utf-8",
            )
            specs = root / "kb_specs.json"
            specs.write_text(
                json.dumps(
                    [
                        {"kb": "kb-a", "kb_dir": str(root / "kba"), "embed_cache": str(root / "a.json")},
                        {"kb": "kb-b", "kb_dir": str(root / "kbb"), "embed_cache": str(root / "b.json")},
                    ]
                ),
                encoding="utf-8",
            )
            fake_embed = root / "fake_embed.sh"
            result = {
                "results": [
                    {
                        "route": "direct",
                        "selected_topic": None,
                        "selected_kb": None,
                        "best_kb": "kb-b",
                        "best_hybrid_score": 0.11,
                        "best_bm25_max": 0.2,
                        "best_emb_max": 0.3,
                        "best_candidate": "topic-b",
                        "score_ms": 1.0,
                    }
                ]
            }
            fake_embed.write_text(
                "#!/bin/sh\ncat > /dev/null\necho '__DELEGATE_JSON__" + json.dumps(result) + "'\n",
                encoding="utf-8",
            )
            fake_embed.chmod(fake_embed.stat().st_mode | stat.S_IEXEC)
            cfg = lore_bot.load_config(
                {
                    "LORE_SHELF_DIR": str(shelf1),
                    "LORE_DELEGATE_SCRIPT": str(delegate),
                    "LORE_PERSONA_FILE": str(persona),
                    "LORE_SLOT_LOCK_FILE": str(root / "slot.lock"),
                    "LORE_EXTRA_MANIFEST_PATHS": str(shelf2 / "manifest.json"),
                    "LORE_KB_SPECS_FILE": str(specs),
                    "LORE_EXTRACT_PY": str(root / "extract.py"),
                    "LORE_EMBED_PYTHON": str(fake_embed),
                    "LORE_QA_LOG_FILE": str(root / "qa.jsonl"),
                    "LORE_WAIT_SWITCH": "0",
                }
            )
            engine = lore_bot.LoreEngine(cfg)
            self.assertEqual(len(engine.all_items), 2)
            self.assertEqual(engine.kb_counts, {"kb-a": 1, "kb-b": 1})
            self.assertEqual(engine.items_by_topic["topic-b"]["_shelf_dir"], str(shelf2))
            res = engine.handle_query(
                "知らない質問です",
                "User",
                10,
                5,
                True,
                history=[{"speaker": "User", "content": "前の質問"}],
            )
            self.assertEqual(res["mode"], "out_of_knowledge")
            self.assertEqual(res["route"], "direct")
            self.assertEqual(res["kb"], "kb-b")
            self.assertEqual(res["hybrid"], 0.11)
