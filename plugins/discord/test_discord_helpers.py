"""Unit tests for pure helper functions in plugins/discord (no Discord/network)."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import tempfile
import unittest
from collections import deque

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


if __name__ == "__main__":
    unittest.main()
