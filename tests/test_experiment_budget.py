from __future__ import annotations

import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock

import pytest

from evaluation.experiment_budget import BudgetExceeded, BudgetLedger, PriceUnavailable
from src.tools import experiment_tools as module
from src.tools.browser import BrowserTool
from src.tools.experiment_tools import GuardedTool, SourceBlocklist, build_experiment_tools


def ledger(tmp_path, **kwargs):
    return BudgetLedger(tmp_path / "budget.jsonl", search_per_call=kwargs.pop("search_per_call", 0.1), **kwargs)


def test_unknown_prices_block_paid_reservations(tmp_path):
    budget = BudgetLedger(tmp_path / "budget.jsonl")
    with pytest.raises(PriceUnavailable):
        budget.reserve("search", 1, "search")
    with pytest.raises(PriceUnavailable):
        budget.estimate_judge(100, 100)
    assert budget.conservative_spent == 0


def test_reservations_unknown_settlements_and_restart(tmp_path):
    budget = ledger(tmp_path, judge_input_per_m=3, judge_output_per_m=9)
    budget.reserve("s1", 0.1, "search")
    budget.reserve("s2", 0.1, "search")
    budget.reserve("j1", budget.estimate_judge(100_000, 10_000), "judge")
    budget.settle("s1", None, {"provider_call_succeeded": True, "estimated_cost_cny": 0.1})
    budget.settle("j1", 0.3)
    restored = BudgetLedger(tmp_path / "budget.jsonl")
    assert restored.search_per_call == 0.1
    assert restored.spent_known == 0.3
    assert restored.reserved == 0.1
    assert restored.conservative_spent == 0.5
    assert restored.snapshot()["estimated_spent"] == 0.1
    assert restored.snapshot()["successful_search_calls"] == 1
    restored.settle("s1", 0.08)
    assert restored.conservative_spent == 0.48
    restored.settle("s1", 0.08)
    assert restored.conservative_spent == 0.48


def test_budget_limit_is_atomic_across_threads_and_instances(tmp_path):
    budgets = [ledger(tmp_path, limit_cny=1) for _ in range(2)]

    def reserve(index):
        try:
            budgets[index % 2].reserve(str(index), 0.1, "search")
            return True
        except BudgetExceeded:
            return False

    with ThreadPoolExecutor(max_workers=6) as executor:
        accepted = list(executor.map(reserve, range(30)))
    assert sum(accepted) == 10
    assert budgets[0].conservative_spent == 1


def test_unlimited_budget_records_usage_without_blocking_reservations(tmp_path):
    budget = ledger(tmp_path, limit_cny=None)
    for index in range(25):
        budget.reserve(f"search-{index}", 0.1, "search")
    snapshot = budget.snapshot()
    assert snapshot["limit_cny"] is None
    assert snapshot["limit_exceeded"] is False
    assert snapshot["reserved"] == 2.5
    restored = BudgetLedger(tmp_path / "budget.jsonl", limit_cny=None)
    assert restored.reserved == 2.5


def test_deadline_prevents_new_reservation_but_allows_settlement(tmp_path, monkeypatch):
    budget = ledger(tmp_path, deadline=time.time() + 30)
    budget.reserve("s1", 0.1, "search")
    monkeypatch.setattr("evaluation.experiment_budget.time.time", lambda: budget.deadline + 1)
    with pytest.raises(BudgetExceeded, match="deadline"):
        budget.reserve("s2", 0.1, "search")
    budget.settle("s1", 0)
    assert budget.conservative_spent == 0


def test_changed_caps_and_damaged_ledger_are_rejected(tmp_path):
    ledger(tmp_path)
    with pytest.raises(ValueError, match="budget limit"):
        BudgetLedger(tmp_path / "budget.jsonl", limit_cny=300)
    with (tmp_path / "budget.jsonl").open("a") as file:
        file.write('{"event":')
    with pytest.raises(json.JSONDecodeError):
        BudgetLedger(tmp_path / "budget.jsonl")


def test_usage_based_upper_estimate_releases_unused_reservation_without_claiming_actual(tmp_path):
    budget = ledger(tmp_path, judge_input_per_m=3, judge_output_per_m=9)
    budget.reserve("judge", 2, "judge")
    budget.settle("judge", None, {"conservative_cost_cny": 0.3, "usage": {"input_tokens": 100_000}})
    totals = budget.snapshot()
    assert totals["spent_known"] == totals["reserved"] == 0
    assert totals["estimated_spent"] == totals["conservative_spent"] == 0.3
    assert totals["entries"]["judge"]["actual"] is None
    assert totals["estimate_upper_bound_breaches"] == 0
    assert BudgetLedger(tmp_path / "budget.jsonl").conservative_spent == 0.3


@pytest.mark.parametrize("estimate", [-1, float("inf"), float("nan")])
def test_invalid_usage_based_estimate_does_not_release_reservation(tmp_path, estimate):
    budget = ledger(tmp_path)
    budget.reserve("search", 0.1, "search")
    with pytest.raises(ValueError):
        budget.settle("search", None, {"conservative_cost_cny": estimate})
    assert budget.reserved == 0.1


def test_usage_estimate_overrun_is_fully_counted_and_blocks_further_calls(tmp_path):
    budget = ledger(tmp_path, limit_cny=1)
    budget.reserve("search", 0.1, "search")
    budget.settle("search", None, {"conservative_cost_cny": 1.2})
    totals = budget.snapshot()
    assert totals["conservative_spent"] == 1.2
    assert totals["estimate_upper_bound_breaches"] == 1
    assert totals["limit_exceeded"]
    with pytest.raises(BudgetExceeded):
        budget.reserve("next", 0.1, "search")


class Search:
    name, description, backend = "web_search", "search", "bocha"

    def __init__(self, result=None):
        self.execute = AsyncMock(return_value=result or {"results": [
            {"title": "Allowed result", "url": "https://allowed.test/article", "snippet": "Good evidence"},
        ], "total": 1})

    def get_openai_tool_schema(self):
        return {"type": "function", "function": {"name": self.name}}


def guarded(tmp_path, tool, **kwargs):
    budget = kwargs.pop("ledger", None)
    if budget is None:
        budget = ledger(tmp_path)
    return GuardedTool(tool, ledger=budget,
                       cache_dir=tmp_path / "cache", access_log=tmp_path / "access.jsonl", **kwargs)


def logs(tmp_path):
    return [json.loads(line) for line in (tmp_path / "access.jsonl").read_text().splitlines()]


def test_search_filters_urls_titles_authors_and_shared_cache_is_single_flight(tmp_path):
    search = Search({"results": [
        {"url": "https://blocked.test/paper", "title": "A"},
        {"url": "https://mirror.test/paper", "title": "The Secret Study"},
        {"url": "https://other.test/paper", "title": "C", "authors": ["Alex Example"]},
        {"url": "https://allowed.test/paper", "title": "Good result"},
    ], "total": 4})
    blocked = {"urls": ["https://blocked.test/paper"], "title": "The Secret Study", "authors": ["Alex Example"]}
    tools = [guarded(tmp_path, search, blocked=blocked, asof="2026-11-10", run_id=str(i)) for i in range(2)]

    async def run():
        return await asyncio.gather(*(tool.execute(query="general topic") for tool in tools))

    results = asyncio.run(run())
    assert results[0] == results[1]
    assert results[0]["total"] == 1
    assert results[0]["results"][0]["title"] == "Good result"
    assert search.execute.await_count == 1
    assert sum(record["cache_hit"] for record in logs(tmp_path)) == 1
    assert ledger(tmp_path).snapshot()["successful_search_calls"] == 1
    assert ledger(tmp_path).spent_known == 0
    assert ledger(tmp_path).conservative_spent == 0.1


def test_cache_separates_exclusion_scopes_and_asof(tmp_path):
    search = Search()
    one = guarded(tmp_path, search, blocked={}, asof="one")
    two = guarded(tmp_path, search, blocked={"urls": ["https://allowed.test/article"]}, asof="one")
    three = guarded(tmp_path, search, blocked={}, asof="two")
    assert len({one._key({"query": "q"}), two._key({"query": "q"}), three._key({"query": "q"})}) == 3


def test_search_errors_are_not_cached_and_not_counted_as_success(tmp_path):
    search = Search({"error": "provider unavailable", "results": []})
    tool = guarded(tmp_path, search)
    for _ in range(2):
        assert "error" in asyncio.run(tool.execute(query="topic"))
    assert search.execute.await_count == 2
    assert not list((tmp_path / "cache").glob("*.json"))
    budget = ledger(tmp_path).snapshot()
    assert budget["successful_search_calls"] == 0
    assert budget["spent_known"] == 0
    assert budget["conservative_spent"] == 0.2  # unknown failure charges remain conservatively covered


def test_missing_price_and_exhausted_budget_never_call_provider(tmp_path):
    search = Search()
    tool = guarded(tmp_path, search, ledger=ledger(tmp_path, search_per_call=None))
    result = asyncio.run(tool.execute(query="topic"))
    assert "PriceUnavailable" in result["error"]
    search.execute.assert_not_awaited()
    assert logs(tmp_path)[0]["provider_called"] is False


def test_source_url_canonicalization_blocks_arxiv_pdf_alias():
    blocklist = SourceBlocklist({"urls": ["https://arxiv.org/abs/2401.12345"]})
    assert blocklist.reason(url="http://arxiv.org/pdf/2401.12345v2.pdf?download=1") == "blocked_url"


class Response:
    def __init__(self, status=200, headers=None, text="<article>Allowed original evidence.</article>"):
        self.status = status
        self.headers = headers or {"Content-Type": "text/html"}
        self.body = text

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def text(self):
        return self.body


class Session:
    def __init__(self, responses):
        self.responses, self.calls = iter(responses), []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return next(self.responses)


def test_browser_blocks_redirect_before_fetching_forbidden_target(tmp_path, monkeypatch):
    session = Session([Response(302, {"Location": "https://blocked.test/paper"})])
    monkeypatch.setattr(module.aiohttp, "ClientSession", lambda **kwargs: session)
    tool = guarded(tmp_path, BrowserTool(), blocked={"urls": ["https://blocked.test/paper"]})
    result = asyncio.run(tool.execute(url="https://allowed.test/redirect"))
    assert result["blocked"] is True
    assert session.calls == [("https://allowed.test/redirect", {"allow_redirects": False})]
    assert logs(tmp_path)[0]["accesses"][-1]["fetched"] is False


def test_browser_precheck_stops_forbidden_urls_without_session(tmp_path, monkeypatch):
    def forbidden_session(**kwargs):
        raise AssertionError("No network should occur")
    monkeypatch.setattr(module.aiohttp, "ClientSession", forbidden_session)
    tool = guarded(tmp_path, BrowserTool(), blocked={"urls": ["https://blocked.test/paper"]})
    result = asyncio.run(tool.execute(url="https://blocked.test/paper"))
    assert result["blocked"]
    assert logs(tmp_path)[0]["provider_called"] is False


@pytest.mark.parametrize("mime", ["application/pdf", "image/png", "application/json"])
def test_browser_non_html_is_an_error_not_evidence(tmp_path, monkeypatch, mime):
    session = Session([Response(headers={"Content-Type": mime})])
    monkeypatch.setattr(module.aiohttp, "ClientSession", lambda **kwargs: session)
    tool = guarded(tmp_path, BrowserTool())
    result = asyncio.run(tool.execute(url="https://allowed.test/file"))
    assert "unsupported_content_type" in result["error"]
    assert not list((tmp_path / "cache").glob("*.json"))


def test_browser_relative_redirect_and_original_text(tmp_path, monkeypatch):
    session = Session([Response(302, {"Location": "/final"}), Response()])
    monkeypatch.setattr(module.aiohttp, "ClientSession", lambda **kwargs: session)
    tool = guarded(tmp_path, BrowserTool())
    result = asyncio.run(tool.execute(url="https://allowed.test/start"))
    assert result == "Allowed original evidence."
    assert session.calls[-1] == ("https://allowed.test/final", {"allow_redirects": False})
    assert logs(tmp_path)[0]["final_url"] == "https://allowed.test/final"


def test_browser_filters_forbidden_title_in_html(tmp_path, monkeypatch):
    session = Session([Response(text="<title>The Secret Study</title><article>hidden original</article>")])
    monkeypatch.setattr(module.aiohttp, "ClientSession", lambda **kwargs: session)
    tool = guarded(tmp_path, BrowserTool(), blocked={"title": "The Secret Study"})
    assert asyncio.run(tool.execute(url="https://mirror.test/paper"))["error"] == "blocked_title"


def test_factory_contains_only_public_research_tools(tmp_path):
    tools = build_experiment_tools(ledger=ledger(tmp_path))
    assert {tool.name for tool in tools} == {"web_search", "browser", "arxiv_reader", "github_reader", "calculator"}


def test_search_session_does_not_leak_across_event_loops(monkeypatch):
    sessions = []
    def create_session(**kwargs):
        session = Session([])
        sessions.append(session)
        return session
    monkeypatch.setattr(module.aiohttp, "ClientSession", create_session)
    seen = []
    async def backend(self, query, top_n):
        seen.append(self._get_session())
        return {"results": []}
    monkeypatch.setattr(module.WebSearchTool, "execute", backend)
    search = module._ScopedWebSearch(backend="bocha")
    for _ in range(2):
        asyncio.run(search.execute("test"))
    assert seen == sessions
    assert sessions[0] is not sessions[1]
