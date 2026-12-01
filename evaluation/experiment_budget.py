"""Durable experiment reservations; estimated charges are never reported as paid bills."""
from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import json
import math
import os
import threading
import time
from decimal import Decimal
from pathlib import Path
from typing import Any


class BudgetExceeded(RuntimeError):
    pass


class PriceUnavailable(RuntimeError):
    pass


def _amount(value: float | Decimal) -> Decimal:
    number = Decimal(str(value))
    if not number.is_finite() or number < 0:
        raise ValueError("A budget amount must be finite and nonnegative")
    return number


def _timestamp(value: float | str | dt.datetime | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if isinstance(value, dt.datetime):
        if value.tzinfo is None:
            raise ValueError("deadline datetime must include a timezone")
        value = value.timestamp()
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("deadline must be finite")
    return value


class BudgetLedger:
    """Append-only ledger, safe across threads/processes sharing one ledger path.

    ``settle(id, None)`` preserves the reserved upper estimate as uncertain spend,
    unless metadata supplies ``conservative_cost_cny`` from actual token usage.
    ``actual`` should only be supplied when a charge is known, or zero for a
    confirmed unbilled request. Settlements may reconcile a prior unknown charge.
    """

    def __init__(
        self, path: str | Path, limit_cny: float | None = 200,
        deadline: float | str | dt.datetime | None = None,
        judge_input_per_m: float | None = None, judge_output_per_m: float | None = None,
        search_per_call: float | None = None,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        config = {
            "limit_cny": float(_amount(limit_cny)) if limit_cny is not None else None,
            "deadline": _timestamp(deadline),
            "judge_input_per_m": judge_input_per_m, "judge_output_per_m": judge_output_per_m,
            "search_per_call": search_per_call,
        }
        for key in ("judge_input_per_m", "judge_output_per_m", "search_per_call"):
            if config[key] is not None:
                config[key] = float(_amount(config[key]))
        with self._file() as stream:
            events = self._read(stream)
            if not events:
                self._append(stream, {"event": "config", "timestamp": time.time(), **config})
                stored = config
            else:
                stored = events[0]
                if stored.get("event") != "config":
                    raise ValueError("Budget ledger has no configuration record")
                # A restart must not silently enlarge the original cap or extend the deadline.
                if config["limit_cny"] != stored["limit_cny"]:
                    raise ValueError("Existing ledger has a different budget limit")
                for key in ("deadline", "judge_input_per_m", "judge_output_per_m", "search_per_call"):
                    if config[key] is not None and config[key] != stored.get(key):
                        raise ValueError(f"Existing ledger has a different {key}")
            for key in config:
                setattr(self, key, stored.get(key))

    @contextlib.contextmanager
    def _file(self):
        with self._lock, self.path.open("a+", encoding="utf-8") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield stream
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _read(stream) -> list[dict[str, Any]]:
        stream.seek(0)
        # A damaged/truncated line is a hard error: ignoring it could release paid reservations.
        return [json.loads(line) for line in stream if line.strip()]

    @staticmethod
    def _append(stream, event: dict[str, Any]) -> None:
        stream.seek(0, os.SEEK_END)
        stream.write(json.dumps(event, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())

    @staticmethod
    def _state(events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        entries: dict[str, dict[str, Any]] = {}
        for event in events[1:]:
            if event["event"] == "reserve":
                entries[event["id"]] = {**event, "settled": False}
            elif event["event"] == "settle":
                entries[event["id"]].update(event, settled=True)
        return entries

    @staticmethod
    def _totals(entries: dict[str, dict[str, Any]]) -> dict[str, Any]:
        known = reserved = estimated = Decimal(0)
        successful_search = 0
        estimate_upper_bound_breaches = 0
        for entry in entries.values():
            if not entry["settled"]:
                reserved += _amount(entry["amount"])
            elif entry["actual"] is None:
                estimated += _amount(entry.get("metadata", {}).get("conservative_cost_cny", entry["amount"]))
            else:
                known += _amount(entry["actual"])
            if entry.get("kind") == "search" and entry.get("metadata", {}).get("provider_call_succeeded"):
                successful_search += 1
            if entry.get("metadata", {}).get("estimate_exceeds_reservation"):
                estimate_upper_bound_breaches += 1
        return {
            "spent_known": float(known), "reserved": float(reserved),
            "estimated_spent": float(estimated), "conservative_spent": float(known + reserved + estimated),
            "successful_search_calls": successful_search, "reservations": len(entries),
            "estimate_upper_bound_breaches": estimate_upper_bound_breaches,
        }

    def check_deadline(self) -> None:
        if self.deadline is not None and time.time() >= self.deadline:
            raise BudgetExceeded("Experiment deadline reached")

    def estimate_search(self) -> float:
        if self.search_per_call is None:
            raise PriceUnavailable("Search price/upper estimate is unknown; paid search is disabled")
        return self.search_per_call

    def estimate_judge(self, input_tokens: int, output_tokens: int) -> float:
        if self.judge_input_per_m is None or self.judge_output_per_m is None:
            raise PriceUnavailable("Judge token prices are unknown; paid judging is disabled")
        return float((_amount(input_tokens) * _amount(self.judge_input_per_m)
                      + _amount(output_tokens) * _amount(self.judge_output_per_m)) / 1_000_000)

    def reserve(self, id: str, amount: float, kind: str) -> None:
        amount_decimal = _amount(amount)
        self.check_deadline()
        if kind == "search":
            self.estimate_search()
        elif kind == "judge":
            self.estimate_judge(0, 0)
        elif kind != 'carry' and amount_decimal:
            raise PriceUnavailable(f"No configured paid-service price for kind {kind!r}")
        with self._file() as stream:
            self.check_deadline()
            entries = self._state(self._read(stream))
            if id in entries:
                existing = entries[id]
                if _amount(existing["amount"]) == amount_decimal and existing["kind"] == kind:
                    return
                raise ValueError(f"Reservation {id} already exists with different parameters")
            if self.limit_cny is not None:
                spend = _amount(self._totals(entries)["conservative_spent"])
                if spend + amount_decimal > _amount(self.limit_cny):
                    raise BudgetExceeded(f"Budget limit {self.limit_cny} CNY would be exceeded")
            self._append(stream, {"event": "reserve", "timestamp": time.time(), "id": id,
                                  "amount": float(amount_decimal), "kind": kind})

    def settle(self, id: str, actual: float | None = None, metadata: dict[str, Any] | None = None) -> None:
        actual_value = float(_amount(actual)) if actual is not None else None
        with self._file() as stream:
            entries = self._state(self._read(stream))
            if id not in entries:
                raise KeyError(f"Unknown reservation {id}")
            entry = entries[id]
            merged_metadata = {**entry.get("metadata", {}), **(metadata or {})}
            if "conservative_cost_cny" in merged_metadata:
                estimate = _amount(merged_metadata["conservative_cost_cny"])
                merged_metadata["conservative_cost_cny"] = float(estimate)
                # The call has already happened. Record the full overrun instead of
                # dropping it or falsely capping the expense at the old reservation.
                merged_metadata["estimate_exceeds_reservation"] = estimate > _amount(entry["amount"])
            if entry["settled"]:
                if entry["actual"] == actual_value and (
                    actual_value is not None or merged_metadata == entry.get("metadata", {})
                ):
                    return
                if entry["actual"] is not None:
                    raise ValueError("A known settlement cannot be overwritten")
            self._append(stream, {"event": "settle", "timestamp": time.time(), "id": id,
                                  "actual": actual_value, "metadata": merged_metadata})

    def snapshot(self) -> dict[str, Any]:
        with self._file() as stream:
            entries = self._state(self._read(stream))
        totals = self._totals(entries)
        return {**totals, "limit_cny": self.limit_cny, "deadline": self.deadline,
                "limit_exceeded": (self.limit_cny is not None
                                   and totals["conservative_spent"] > self.limit_cny),
                "deadline_reached": self.deadline is not None and time.time() >= self.deadline,
                "entries": entries}

    @property
    def spent_known(self) -> float:
        return self.snapshot()["spent_known"]

    @property
    def reserved(self) -> float:
        return self.snapshot()["reserved"]

    @property
    def conservative_spent(self) -> float:
        return self.snapshot()["conservative_spent"]
