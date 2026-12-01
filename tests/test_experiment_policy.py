from __future__ import annotations

import asyncio
import copy
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.models import experiment_policy as module
from src.models.experiment_policy import ExperimentPolicy, ExperimentUsageCollector, reconcile_usage


class Tokenizer:
    def __init__(self, count=32):
        self.count = count
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((copy.deepcopy(messages), copy.deepcopy(kwargs)))
        return list(range(self.count))

    def encode(self, text, **kwargs):
        return list(range(len(text)))


def response(content="Answer", tool_calls=None, usage=True):
    return {
        "choices": [{"message": {"content": content, "tool_calls": tool_calls}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50} if usage else None,
    }


@pytest.fixture
def client(monkeypatch):
    create = Mock(return_value=response())
    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    constructor = Mock(return_value=fake)
    monkeypatch.setattr(module, "OpenAI", constructor)
    monkeypatch.setattr(module.time, "sleep", Mock())
    return fake, constructor


def policy(tmp_path, **kwargs):
    return ExperimentPolicy(
        model_name="local-model", base_url="http://localhost:8000/v1", artifact_dir=tmp_path,
        tokenizer=kwargs.pop("tokenizer", Tokenizer()), **kwargs,
    )


def artifacts(tmp_path):
    return [json.loads(path.read_text()) for path in tmp_path.glob("call_*.json")]


def test_full_request_is_budgeted_without_character_truncation(client, tmp_path):
    fake, constructor = client
    model = policy(tmp_path, timeout=27)
    messages = [{"role": "user", "content": "evidence " * 6000}]
    before = copy.deepcopy(messages)
    result = model(messages)
    request = fake.chat.completions.create.call_args.kwargs
    assert request["messages"] == before == messages
    assert request["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert constructor.call_args.kwargs["max_retries"] == 0
    assert constructor.call_args.kwargs["timeout"] == 27
    assert model.tokenizer.calls[0][1] == {
        "tokenize": True, "add_generation_prompt": True, "enable_thinking": False,
    }
    assert result.content == "Answer"
    assert result.usage["input_tokens"] == 40
    assert not model.was_truncated
    saved = artifacts(tmp_path)[0]
    assert saved["request"] == request
    assert saved["response"] == response()


def test_budget_overflow_fails_before_api_and_records_failure(client, tmp_path):
    model = policy(tmp_path, tokenizer=Tokenizer(80), max_tokens=30, context_length=100)
    with pytest.raises(RuntimeError, match="CONTEXT_LENGTH_EXCEEDED"):
        model([{"role": "user", "content": "question"}])
    client[0].chat.completions.create.assert_not_called()
    saved = artifacts(tmp_path)[0]
    assert saved["estimated_input_tokens"] == 80
    assert saved["status"] == "failed"
    assert saved["attempts"] == []
    assert model.usage_collector.snapshot()["failed_calls"] == 1


def test_tokenizer_is_required_for_budget(client, tmp_path):
    model = policy(tmp_path, tokenizer=None)
    with pytest.raises(RuntimeError, match="TOKENIZER_REQUIRED"):
        model([{"role": "user", "content": "question"}])
    client[0].chat.completions.create.assert_not_called()


def test_thought_separate_and_tool_arguments_are_json_strings(client, tmp_path):
    fake, _ = client
    fake.chat.completions.create.return_value = response(
        "<think>private reasoning</think>Final answer",
        [{"id": "call_1", "type": "function", "function": {"name": "search", "arguments": {"q": "test"}}}],
    )
    model = policy(tmp_path)
    result = model([{"role": "user", "content": "question"}])
    assert result.content == "Final answer"
    assert result.thought == "private reasoning"
    assert json.loads(result.tool_calls[0].function.arguments) == {"q": "test"}
    saved = artifacts(tmp_path)[0]
    assert "<think>" in saved["response"]["choices"][0]["message"]["content"]
    assert "<think>" not in saved["content"]


def test_tools_are_task_scoped_and_template_includes_tool_schema(client, tmp_path):
    model = policy(tmp_path)
    messages = [{"role": "user", "content": "question"}]

    async def worker(name):
        tools = [{"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}]
        model.set_tools(tools)
        await asyncio.sleep(0)
        await asyncio.to_thread(model, messages)

    async def run():
        await asyncio.gather(worker("first"), worker("second"))

    asyncio.run(run())
    requests = client[0].chat.completions.create.call_args_list
    assert {call.kwargs["tools"][0]["function"]["name"] for call in requests} == {"first", "second"}
    assert {kwargs["tools"][0]["function"]["name"] for _, kwargs in model.tokenizer.calls} == {"first", "second"}
    model(messages)
    assert "tools" not in client[0].chat.completions.create.call_args.kwargs


def test_template_converts_history_arguments_without_mutating_api_request(client, tmp_path):
    model = policy(tmp_path)
    messages = [{"role": "assistant", "content": None, "tool_calls": [
        {"id": "a", "type": "function", "function": {"name": "search", "arguments": '{"q":"test"}'}},
    ]}, {"role": "tool", "tool_call_id": "a", "content": "found"}]
    model(messages)
    template = model.tokenizer.calls[0][0]
    sent = client[0].chat.completions.create.call_args.kwargs["messages"]
    assert template[0]["tool_calls"][0]["function"]["arguments"] == {"q": "test"}
    assert sent == messages


class RequestError(Exception):
    def __init__(self, status, message="failure"):
        super().__init__(message)
        self.status_code = status


@pytest.mark.parametrize("status", [429, 500, 503])
def test_one_retry_for_transient_server_error(client, tmp_path, status):
    create = client[0].chat.completions.create
    create.side_effect = [RequestError(status), response()]
    model = policy(tmp_path)
    assert model([{"role": "user", "content": "question"}]).content == "Answer"
    saved = artifacts(tmp_path)[0]
    assert [attempt["status"] for attempt in saved["attempts"]] == ["failed", "success"]
    assert model.usage_collector.snapshot()["attempts"] == 2
    assert model.usage_totals["input_tokens"] == 40


@pytest.mark.parametrize("status,attempts", [(400, 1), (401, 1), (429, 2), (503, 2)])
def test_model_failure_is_raised_and_secret_is_redacted(client, tmp_path, status, attempts):
    create = client[0].chat.completions.create
    create.side_effect = RequestError(status, "failure with secret-token")
    model = policy(tmp_path, api_key="secret-token")
    with pytest.raises(RuntimeError, match="EXPERIMENT_MODEL_FAILED") as caught:
        model([{"role": "user", "content": "question"}])
    assert create.call_count == attempts
    assert "secret-token" not in str(caught.value)
    saved = artifacts(tmp_path)[0]
    assert saved["status"] == "failed"
    assert "secret-token" not in json.dumps(saved)
    assert model.usage_collector.snapshot()["failed_calls"] == 1


def test_failed_empty_answer_still_accounts_for_incurred_usage(client, tmp_path):
    client[0].chat.completions.create.return_value = response("<think>unfinished reasoning")
    model = policy(tmp_path)
    with pytest.raises(RuntimeError, match="EMPTY_MODEL_RESPONSE"):
        model([{"role": "user", "content": "question"}])
    assert model.usage_totals["total_tokens"] == 50
    assert artifacts(tmp_path)[0]["thought"] == "unfinished reasoning"


def test_shared_collector_records_multiple_policies_and_concurrent_calls(client, tmp_path):
    collector = ExperimentUsageCollector()
    models = [policy(tmp_path, usage_collector=collector) for _ in range(2)]
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(lambda i: models[i % 2]([{"role": "user", "content": str(i)}]), range(12)))
    totals = collector.snapshot()
    assert totals["calls"] == totals["successful_calls"] == totals["attempts"] == 12
    assert totals["input_tokens"] == 480
    assert totals["failed_calls"] == 0
    assert models[0].usage_totals["input_tokens"] == models[1].usage_totals["input_tokens"] == 240
    assert len(artifacts(tmp_path)) == 12
    totals["records"].clear()
    assert len(collector.snapshot()["records"]) == 12


def test_missing_api_usage_is_explicitly_estimated(client, tmp_path):
    client[0].chat.completions.create.return_value = response("Answer", usage=False)
    model = policy(tmp_path)
    result = model([{"role": "user", "content": "question"}])
    assert result.usage == {"input_tokens": 32, "output_tokens": 6, "total_tokens": 38, "usage_estimated": True}
    assert model.usage_totals["usage_estimated"] is True


@pytest.mark.parametrize("finish_reason", ["stop", "length", "tool_calls"])
def test_finish_reason_is_propagated_without_rewriting_raw_response(client, tmp_path, finish_reason):
    raw = response("Generated text")
    raw["choices"][0]["finish_reason"] = finish_reason
    client[0].chat.completions.create.return_value = raw
    result = policy(tmp_path)([{"role": "user", "content": "question"}])
    assert result.finish_reason == finish_reason
    assert artifacts(tmp_path)[0]["response"] == raw


def test_unknown_failure_usage_is_not_presented_as_measured_zero(client, tmp_path):
    client[0].chat.completions.create.side_effect = RequestError(400)
    model = policy(tmp_path)
    with pytest.raises(RuntimeError):
        model([{"role": "user", "content": "question"}])
    totals = model.usage_collector.snapshot()
    assert totals["input_tokens"] == 0  # sum of known calls only
    assert totals["usage_missing_calls"] == 1
    assert totals["usage_estimated"] is True
    assert reconcile_usage(tmp_path)["usage_missing_calls"] == 1


def test_reconcile_recovers_late_response_and_flags_pending_files(tmp_path):
    late = {"call_id": "late", "status": "success", "attempts": [{}], "response": response()}
    (tmp_path / "call_late.json").write_text(json.dumps(late))
    (tmp_path / "call_pending.json").write_text(json.dumps({"call_id": "pending", "status": "pending"}))
    (tmp_path / "call_broken.json").write_text('{"status":')
    totals = reconcile_usage(tmp_path)
    assert totals["input_tokens"] == 40
    assert totals["output_tokens"] == 10
    assert totals["total_tokens"] == 50
    assert totals["usage_missing_calls"] == 2
    assert totals["usage_estimated"] is True
    assert totals["calls"] == 3
