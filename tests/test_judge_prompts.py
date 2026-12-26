from __future__ import annotations

from cag_gateway.memory import (
    CHANNEL_JUDGE_CONTRACT_PROMPT,
    JUDGE_CONTRACT_PROMPT,
    JUDGE_DELIMITER,
    JUDGE_REMINDER,
    MemoryEngine,
)


def test_judge_reminder_avoids_salient_reminder_wording() -> None:
    assert "リマインダ" not in JUDGE_REMINDER
    assert "【出力形式】" in JUDGE_REMINDER
    assert "言及せず" in JUDGE_REMINDER
    assert "必ず" in JUDGE_REMINDER
    assert JUDGE_DELIMITER in JUDGE_REMINDER
    assert '{"corrections": []}' in JUDGE_REMINDER
    assert JUDGE_REMINDER.startswith("\n")


def test_judge_contracts_preserve_delimiter_and_non_mention_rule() -> None:
    for prompt in (JUDGE_CONTRACT_PROMPT, CHANNEL_JUDGE_CONTRACT_PROMPT):
        assert "リマインダ" not in prompt
        assert JUDGE_DELIMITER in prompt
        assert '{"corrections": []}' in prompt
        assert "触れてはいけません" in prompt


def test_append_judge_reminder_and_split_judgment_contract() -> None:
    original = [{"role": "user", "content": "お疲れ様"}]
    with_reminder = MemoryEngine._append_judge_reminder(original)
    assert original == [{"role": "user", "content": "お疲れ様"}]
    assert with_reminder[-1]["content"] == f"お疲れ様{JUDGE_REMINDER}"
    assert "リマインダ" not in with_reminder[-1]["content"]

    multimodal_original = [{"role": "user", "content": [{"type": "text", "text": "写真を見て"}]}]
    multimodal_with_reminder = MemoryEngine._append_judge_reminder(multimodal_original)
    assert multimodal_original == [{"role": "user", "content": [{"type": "text", "text": "写真を見て"}]}]
    assert multimodal_with_reminder[-1]["content"] == [
        {"type": "text", "text": "写真を見て"},
        {"type": "text", "text": JUDGE_REMINDER.lstrip("\n")},
    ]

    res = {"choices": [{"message": {"content": f'お疲れ様でした！\n{JUDGE_DELIMITER}\n{{"corrections": []}}'}}]}
    judgment = MemoryEngine._split_judgment(res)
    assert judgment == {"present": True, "ok": True, "judgment": {"corrections": []}}
    assert res["choices"][0]["message"]["content"] == "お疲れ様でした！"
