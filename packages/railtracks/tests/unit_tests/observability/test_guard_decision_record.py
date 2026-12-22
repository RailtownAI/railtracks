import hashlib
import json
from pathlib import Path

import pytest
from railtracks.guardrails import GuardrailDecision
from railtracks.llm import AssistantMessage, MessageHistory, SystemMessage, UserMessage
from railtracks.observability.writers.jsonl._media import MediaStore
from railtracks.observability.writers.jsonl._serialize import RTObserverEncoder

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


def _record(value: object, media: MediaStore | None = None):
    return json.loads(json.dumps(value, cls=RTObserverEncoder, media=media))


@pytest.mark.parametrize(
    "decision, action",
    [
        (GuardrailDecision.allow(reason="why"), "allow"),
        (GuardrailDecision.block(reason="why"), "block"),
        (
            GuardrailDecision.transform_messages(
                MessageHistory([UserMessage("[email]")]), reason="why"
            ),
            "transform",
        ),
        (
            GuardrailDecision.transform_output(AssistantMessage("[email]"), "why"),
            "transform",
        ),
    ],
)
def test_every_decision_records_its_action_and_reason(
    decision: GuardrailDecision, action: str
):
    recorded = _record(decision)

    assert recorded["action"] == action
    assert recorded["reason"] == "why"


def test_transformed_messages_are_recorded_like_any_message_history():
    history = MessageHistory([SystemMessage("be brief"), UserMessage("[email]")])

    recorded = _record(GuardrailDecision.transform_messages(history, reason="why"))

    assert recorded["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "[email]"},
    ]
    assert recorded["messages"] == _record(history)


def test_transformed_output_is_recorded_like_any_message():
    message = AssistantMessage("[email]")

    recorded = _record(GuardrailDecision.transform_output(message, reason="why"))

    assert recorded["output_message"] == {"role": "assistant", "content": "[email]"}
    assert recorded["output_message"] == _record(message)


def test_attachment_in_a_transform_is_saved_to_the_media_store(tmp_path: Path):
    history = MessageHistory([UserMessage("look", attachment=PNG_BYTES)])
    sha256 = hashlib.sha256(PNG_BYTES).hexdigest()

    recorded = _record(
        GuardrailDecision.transform_messages(history, reason="why"),
        media=MediaStore(tmp_path),
    )

    [message] = recorded["messages"]
    assert message["content"][1]["sha256"] == sha256
    assert (tmp_path / sha256).read_bytes() == PNG_BYTES


def test_unknown_object_in_meta_does_not_lose_the_decision():
    class Score:
        def __str__(self) -> str:
            return "0.9"

    recorded = _record(GuardrailDecision.block("why", meta={"score": Score()}))

    assert recorded["action"] == "block"
    assert recorded["meta"]["score"].endswith("0.9")
