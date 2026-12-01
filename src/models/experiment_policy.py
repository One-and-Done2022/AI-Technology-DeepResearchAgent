"""OpenAI-compatible experiment client with explicit token budgets and raw artifacts."""
from __future__ import annotations

import copy
import json
import logging
import re
import threading
import time
import uuid
from contextvars import ContextVar
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from openai import OpenAI

from .vllm_policy import OpenAICompatibleDict

logger = logging.getLogger(__name__)
_UNSET = object()
_THINK = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


class ExperimentUsageCollector:
    """Share one collector across a run's policies; snapshots are independent copies."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: list[dict[str, Any]] = []

    def record(self, record: dict[str, Any]) -> None:
        with self._lock:
            self._records.append(copy.deepcopy(record))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            records = copy.deepcopy(self._records)
        totals: dict[str, Any] = {
            "input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
            "usage_estimated": False, "calls": len(records), "successful_calls": 0,
            "failed_calls": 0, "attempts": 0, "records": records, "usage_missing_calls": 0,
        }
        for record in records:
            totals["successful_calls" if record["status"] == "success" else "failed_calls"] += 1
            totals["attempts"] += record["attempts"]
            usage = record.get("usage") or {}
            missing = record.get("status") == "pending" or any(
                usage.get(key) is None for key in ("input_tokens", "output_tokens", "total_tokens")
            )
            totals["usage_missing_calls"] += int(missing)
            for key in ("input_tokens", "output_tokens", "total_tokens"):
                totals[key] += usage.get(key) or 0
            totals["usage_estimated"] |= missing or usage.get("usage_estimated", False)
        return totals


def reconcile_usage(artifact_dir: str | Path) -> dict[str, Any]:
    """Recompute known usage from final raw files, including calls that finished late.

    Counts are sums of known usage, with unknown/pending calls explicitly flagged.
    A damaged in-flight file counts as missing rather than silently disappearing.
    """
    collector = ExperimentUsageCollector()
    for path in sorted(Path(artifact_dir).rglob("call_*.json")):
        try:
            artifact = json.loads(path.read_text(encoding="utf-8"))
            usage = artifact.get("usage")
            if not usage:
                raw = artifact.get("response", {}).get("usage") or {}
                if raw.get("prompt_tokens") is not None and raw.get("completion_tokens") is not None:
                    usage = {
                        "input_tokens": int(raw["prompt_tokens"]), "output_tokens": int(raw["completion_tokens"]),
                        "total_tokens": int(raw.get("total_tokens") or raw["prompt_tokens"] + raw["completion_tokens"]),
                        "usage_estimated": False,
                    }
            collector.record({
                "call_id": artifact.get("call_id", path.stem), "status": artifact.get("status", "pending"),
                "attempts": len(artifact.get("attempts", [])), "usage": usage, "artifact_path": str(path),
            })
        except (OSError, ValueError, TypeError) as error:
            collector.record({"call_id": path.stem, "status": "pending", "attempts": 0,
                              "usage": None, "artifact_path": str(path), "error": type(error).__name__})
    return collector.snapshot()


def _plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if hasattr(value, "__dict__"):
        return _plain(vars(value))
    return value


def _split_thought(content: str, reasoning: str | None) -> tuple[str, str]:
    thoughts = [reasoning] if reasoning else []
    thoughts.extend(_THINK.findall(content))
    answer = _THINK.sub("", content)
    if "</think>" in answer:
        thought, answer = answer.split("</think>", 1)
        thoughts.append(thought)
    if "<think>" in answer:
        answer, thought = answer.split("<think>", 1)
        thoughts.append(thought)
    return answer.strip(), "\n".join(part.strip() for part in thoughts if part.strip())


class ExperimentPolicy:
    """A strict client: no history truncation, no global limiter, no fake answers.

    Token counts use the provided local tokenizer's chat template, including tools
    and the generation prefix. The server must use the same template/tokenizer;
    observed API usage remains the source of measured input-token consumption.
    """

    def __init__(
        self, model_name: str, base_url: str, api_key: str = "EMPTY",
        temperature: float = 0.2, top_p: float = 1, max_tokens: int = 2048,
        timeout: float = 120, tokenizer: Any = None, context_length: int = 32768,
        artifact_dir: str | Path | None = None,
        usage_collector: ExperimentUsageCollector | None = None,
    ) -> None:
        if max_tokens < 1 or context_length <= max_tokens:
            raise ValueError("context_length must exceed positive max_tokens")
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)
        self.model_name = model_name
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.tokenizer = tokenizer
        self.context_length = context_length
        self.artifact_dir = Path(artifact_dir) if artifact_dir is not None else None
        if self.artifact_dir is not None:
            self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self._api_key = api_key
        url = urlsplit(base_url)
        host = url.hostname or ""
        if ":" in host:
            host = f"[{host}]"
        if url.port is not None:
            host += f":{url.port}"
        self.endpoint = urlunsplit((url.scheme, host, url.path, "", ""))
        self._tools: ContextVar[Any] = ContextVar(f"experiment_tools_{id(self)}", default=None)
        self._local_usage = ExperimentUsageCollector()
        self.usage_collector = usage_collector if usage_collector is not None else self._local_usage
        self.was_truncated = False

    @property
    def usage_totals(self) -> dict[str, Any]:
        totals = self._local_usage.snapshot()
        return {key: totals[key] for key in ("input_tokens", "output_tokens", "total_tokens", "usage_estimated")}

    def set_tools(self, tools: list[dict] | None) -> None:
        """Tools belong to the current task context, not the shared SDK client."""
        self._tools.set(copy.deepcopy(tools))

    def estimate_input_tokens(self, messages: list[dict], tools: list[dict] | None = None) -> int:
        if self.tokenizer is None:
            raise RuntimeError("[TOKENIZER_REQUIRED] Supply the local model tokenizer for experiment budgets")
        template_messages = copy.deepcopy(messages)
        # Hugging Face templates accept objects; the HTTP API requires JSON strings.
        for message in template_messages:
            for call in message.get("tool_calls") or []:
                function = call.get("function", {})
                if isinstance(function.get("arguments"), str):
                    function["arguments"] = json.loads(function["arguments"])
        kwargs: dict[str, Any] = {
            "tokenize": True, "add_generation_prompt": True, "enable_thinking": False,
        }
        if tools:
            kwargs["tools"] = tools
        ids = self.tokenizer.apply_chat_template(template_messages, **kwargs)
        if isinstance(ids, dict):
            ids = ids["input_ids"]
        if hasattr(ids, "shape"):
            return int(ids.shape[-1])
        if ids and isinstance(ids[0], (list, tuple)):
            ids = ids[0]
        return len(ids)

    def _save(self, path: Path | None, artifact: dict[str, Any]) -> None:
        if path is None:
            return
        serialized = json.dumps(artifact, ensure_ascii=False, indent=2)
        if self._api_key and self._api_key != "EMPTY":
            serialized = serialized.replace(self._api_key, "[REDACTED]")
        temporary = path.with_suffix(".tmp")
        temporary.write_text(serialized + "\n", encoding="utf-8")
        temporary.replace(path)

    def _usage(self, raw: dict[str, Any], input_tokens: int) -> dict[str, Any]:
        usage = raw.get("usage")
        if usage and usage.get("prompt_tokens") is not None and usage.get("completion_tokens") is not None:
            prompt, completion = int(usage["prompt_tokens"]), int(usage["completion_tokens"])
            return {
                "input_tokens": prompt, "output_tokens": completion,
                "total_tokens": int(usage.get("total_tokens") or prompt + completion),
                "usage_estimated": False,
            }
        message = raw["choices"][0]["message"]
        text = (message.get("content") or "") + (message.get("reasoning_content") or "")
        if message.get("tool_calls"):
            text += json.dumps(message["tool_calls"], ensure_ascii=False)
        completion = len(self.tokenizer.encode(text, add_special_tokens=False))
        return {
            "input_tokens": input_tokens, "output_tokens": completion,
            "total_tokens": input_tokens + completion, "usage_estimated": True,
        }

    def __call__(self, messages: list[dict], *, tools: Any = _UNSET) -> OpenAICompatibleDict:
        call_id = uuid.uuid4().hex
        started = time.monotonic()
        path = self.artifact_dir / f"call_{call_id}.json" if self.artifact_dir is not None else None
        request: dict[str, Any] = {
            "model": self.model_name, "messages": copy.deepcopy(messages),
            "temperature": self.temperature, "top_p": self.top_p, "max_tokens": self.max_tokens,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        }
        selected_tools = copy.deepcopy(self._tools.get() if tools is _UNSET else tools)
        if selected_tools:
            request.update(tools=selected_tools, tool_choice="auto")
        artifact: dict[str, Any] = {
            "call_id": call_id, "endpoint": self.endpoint, "request": request,
            "context_length": self.context_length, "attempts": [], "status": "pending",
        }
        usage = None
        try:
            estimated = self.estimate_input_tokens(request["messages"], selected_tools)
            artifact["estimated_input_tokens"] = estimated
            if estimated + self.max_tokens > self.context_length:
                raise RuntimeError(
                    f"[CONTEXT_LENGTH_EXCEEDED] input={estimated} + output={self.max_tokens} "
                    f"> context_length={self.context_length}"
                )
            for attempt in range(1, 3):
                attempt_record: dict[str, Any] = {"attempt": attempt, "status": "pending"}
                artifact["attempts"].append(attempt_record)
                self._save(path, artifact)
                logger.info("Experiment model call %s attempt %s endpoint %s", call_id, attempt, self.endpoint)
                try:
                    response = self.client.chat.completions.create(**request)
                    raw = _plain(response)
                    attempt_record.update(status="success", response=raw)
                    artifact["response"] = raw
                    break
                except Exception as error:
                    status = getattr(error, "status_code", None)
                    error_text = str(error)
                    if self._api_key and self._api_key != "EMPTY":
                        error_text = error_text.replace(self._api_key, "[REDACTED]")
                    attempt_record.update(status="failed", error_type=type(error).__name__,
                                          error=error_text, status_code=status)
                    self._save(path, artifact)
                    if attempt == 2 or not (status == 429 or isinstance(status, int) and 500 <= status < 600):
                        raise
                    logger.warning("Experiment model call %s retrying status %s", call_id, status)
                    time.sleep(1.0)
            usage = self._usage(raw, estimated)
            artifact["usage"] = usage
            raw_message = raw["choices"][0]["message"]
            content, thought = _split_thought(raw_message.get("content") or "", raw_message.get("reasoning_content"))
            calls = []
            for call in raw_message.get("tool_calls") or []:
                function = call["function"]
                arguments = function["arguments"]
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments, ensure_ascii=False)
                calls.append(OpenAICompatibleDict(
                    id=call["id"], type=call.get("type", "function"),
                    function=OpenAICompatibleDict(name=function["name"], arguments=arguments),
                ))
            artifact.update(content=content, thought=thought)
            if not content and not calls:
                raise RuntimeError("[EMPTY_MODEL_RESPONSE] Model returned no answer or tool calls")
            result = OpenAICompatibleDict(
                role="assistant", content=content, tool_calls=calls, usage=usage, thought=thought,
                finish_reason=raw["choices"][0].get("finish_reason"), call_id=call_id,
            )
            artifact["status"] = "success"
            return result
        except Exception as error:
            error_text = str(error)
            if self._api_key and self._api_key != "EMPTY":
                error_text = error_text.replace(self._api_key, "[REDACTED]")
            artifact.update(status="failed", error_type=type(error).__name__, error=error_text)
            raise RuntimeError(f"[EXPERIMENT_MODEL_FAILED] {error_text}") from error
        finally:
            artifact["elapsed_seconds"] = time.monotonic() - started
            record = {
                "call_id": call_id, "model": self.model_name, "endpoint": self.endpoint,
                "status": artifact["status"], "attempts": len(artifact["attempts"]),
                "usage": usage, "elapsed_seconds": artifact["elapsed_seconds"],
                "artifact_path": str(path) if path is not None else None,
            }
            if "error" in artifact:
                record["error"] = artifact["error"]
            self._local_usage.record(record)
            if self.usage_collector is not self._local_usage:
                self.usage_collector.record(record)
            self._save(path, artifact)


OpenAIExperimentPolicy = ExperimentPolicy
UsageCollector = ExperimentUsageCollector
