"""Auditable experiment tools with source exclusions, safe redirects and shared caching."""
from __future__ import annotations

import asyncio
import contextlib
import copy
import fcntl
import hashlib
import json
import os
import re
import time
import uuid
from contextvars import ContextVar
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urljoin, urlsplit

import aiohttp

from evaluation.experiment_budget import BudgetLedger
from .arxiv_reader import ArxivReaderTool
from .browser import BrowserTool
from .calculator import CalculatorTool
from .github_reader import GitHubReaderTool
from .web_search import WebSearchTool


def _compact(text: Any) -> str:
    return "".join(char for char in unquote(str(text)).casefold() if char.isalnum())


def _url_key(value: str) -> str:
    parsed = urlsplit(value if "://" in value else "https://" + value)
    host = (parsed.hostname or "").casefold().removeprefix("www.")
    path = unquote(parsed.path).casefold().rstrip("/")
    if host in {"arxiv.org", "export.arxiv.org"}:
        path = re.sub(r"^/(?:pdf|abs)/", "/", path)
        path = re.sub(r"(?:v\d+)?(?:\.pdf)?$", "", path)
        host = "arxiv.org"
    if host == "dx.doi.org":
        host = "doi.org"
    if host == "api.github.com" and path.startswith("/repos/"):
        host, path = "github.com", path.removeprefix("/repos")
    return host + path


class SourceBlocklist:
    def __init__(self, blocked: dict[str, Any] | None = None) -> None:
        self.blocked = copy.deepcopy(blocked or {})
        def values(key):
            value = self.blocked.get(key) or []
            return [value] if isinstance(value, str) else value
        self.urls = [_url_key(url) for url in values("urls") if url]
        self.titles = [_compact(title) for title in values("title") + values("titles") if title]
        self.authors = [_compact(author) for author in values("authors") if author]
        self.digest = hashlib.sha256(json.dumps(self.blocked, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def reason(self, *, url: str = "", title: str = "", authors: Any = None, text: str = "") -> str | None:
        if url:
            candidate = _url_key(url)
            if any(candidate == forbidden or candidate.startswith(forbidden + "/") for forbidden in self.urls):
                return "blocked_url"
        joined = _compact(" ".join([title, text, str(authors or "")]))
        if any(title and title in joined for title in self.titles):
            return "blocked_title"
        if any(author and author in joined for author in self.authors):
            return "blocked_author"
        return None

    def item_reason(self, item: dict[str, Any]) -> str | None:
        for field in ("url", "html_url", "pdf_url", "doi"):
            reason = self.reason(url=str(item.get(field) or ""))
            if reason:
                return reason
        return self.reason(title=str(item.get("title") or item.get("full_name") or ""),
                           authors=item.get("authors"), text=json.dumps(item, ensure_ascii=False))


class GuardedTool:
    def __init__(
        self, tool: Any, *, ledger: BudgetLedger, blocked: dict[str, Any] | None = None,
        cache_dir: str | Path | None = None, access_log: str | Path | None = None,
        asof: str = "", run_id: str = "",
    ) -> None:
        self.tool = tool
        self.name, self.description = tool.name, tool.description
        self.ledger = ledger
        self.blocklist = SourceBlocklist(blocked)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.access_log = Path(access_log) if access_log is not None else None
        self.asof, self.run_id = asof, run_id
        self.backend = getattr(tool, "backend", self.name)
        for path in (self.cache_dir, self.access_log.parent if self.access_log else None):
            if path is not None:
                path.mkdir(parents=True, exist_ok=True)

    def get_openai_tool_schema(self) -> dict[str, Any]:
        return self.tool.get_openai_tool_schema()

    def _key(self, arguments: dict[str, Any]) -> str:
        data = {"version": 1, "tool": self.name, "backend": self.backend,
                "arguments": arguments, "asof": self.asof, "blocked_hash": self.blocklist.digest}
        return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def _append_log(self, record: dict[str, Any]) -> None:
        if self.access_log is None:
            return
        serialized = json.dumps(record, ensure_ascii=False)
        for key in ("bocha_key", "serpapi_key", "bing_key", "metaso_key", "ss_api_key", "token"):
            secret = getattr(self.tool, key, None)
            if secret:
                serialized = serialized.replace(secret, "[REDACTED]")
        with self.access_log.open("a", encoding="utf-8") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                stream.write(serialized + "\n")
                stream.flush()
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    @contextlib.asynccontextmanager
    async def _cache_lock(self, key: str):
        if self.cache_dir is None:
            yield
            return
        with (self.cache_dir / f"{key}.lock").open("a") as stream:
            while True:
                self.ledger.check_deadline()
                try:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    await asyncio.sleep(0.05)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def _precheck(self, arguments: dict[str, Any]) -> str | None:
        if self.name == "browser":
            url = str(arguments.get("url") or "")
            if urlsplit(url).scheme not in {"http", "https"}:
                return "unsupported_url_scheme"
            return self.blocklist.reason(url=url)
        if self.name == "github_reader":
            owner, repo = GitHubReaderTool.parse_repository(arguments.get("repository", ""))
            return self.blocklist.reason(url=f"https://github.com/{owner}/{repo}", authors=owner)
        if self.name == "arxiv_reader" and arguments.get("paper_id"):
            paper_id = str(arguments["paper_id"])
            for url in (paper_id, f"https://arxiv.org/abs/{paper_id}", f"https://doi.org/{paper_id}"):
                reason = self.blocklist.reason(url=url)
                if reason:
                    return reason
        return self.blocklist.reason(text=str(arguments.get("query") or ""))

    def _filter(self, result: Any) -> tuple[Any, list[dict[str, Any]]]:
        removed: list[dict[str, Any]] = []
        if isinstance(result, dict):
            if result.get("error"):
                error = {"error": str(result["error"]), "results": [], "papers": []}
                if result.get("blocked"):
                    error["blocked"] = True
                return error, removed
            result = copy.deepcopy(result)
            for field in ("results", "papers"):
                if field not in result:
                    continue
                kept = []
                for item in result[field]:
                    reason = self.blocklist.item_reason(item) if isinstance(item, dict) else "invalid_source"
                    if reason:
                        removed.append({"reason": reason, "source": item})
                    else:
                        kept.append(item)
                result[field] = kept
                if field == "results":
                    result["total"] = len(kept)
            if self.name == "github_reader":
                reason = self.blocklist.item_reason(result)
                if reason:
                    return {"error": reason, "blocked": True}, [{"reason": reason, "source": result}]
        elif isinstance(result, str) and result.lstrip().startswith(("[Browser Error]", "[Browser Warning]", "[Calculator Error]")):
            return {"error": result}, removed
        return result, removed

    async def _browser(self, arguments: dict[str, Any], record: dict[str, Any]) -> Any:
        url = str(arguments["url"])
        max_chars = int(arguments.get("max_chars", 8000))
        if max_chars < 1:
            return {"error": "max_chars must be positive"}
        extractor = self.tool if isinstance(self.tool, BrowserTool) else BrowserTool()
        record["accesses"] = []
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=extractor.timeout), headers={"User-Agent": extractor.user_agent},
        ) as session:
            for _ in range(6):
                self.ledger.check_deadline()
                reason = self.blocklist.reason(url=url)
                if urlsplit(url).scheme not in {"http", "https"}:
                    reason = "unsupported_url_scheme"
                if reason:
                    record["accesses"].append({"url": url, "fetched": False, "reason": reason})
                    return {"error": reason, "blocked": True}
                access = {"url": url, "fetched": True}
                record["accesses"].append(access)
                async with session.get(url, allow_redirects=False) as response:
                    access["status"] = response.status
                    if response.status in {301, 302, 303, 307, 308}:
                        location = response.headers.get("Location")
                        if not location:
                            return {"error": "Redirect response has no Location"}
                        url = urljoin(url, location)
                        continue
                    if response.status != 200:
                        return {"error": f"Browser HTTP {response.status}"}
                    mime = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
                    if mime not in {"text/html", "application/xhtml+xml"}:
                        return {"error": f"unsupported_content_type: {mime or 'missing'}"}
                    html = await response.text()
                    reason = self.blocklist.reason(text=html)
                    if reason:
                        return {"error": reason, "blocked": True}
                    text = extractor._clean_text(extractor._extract_text(html))
                    if not text:
                        return {"error": "No meaningful page content extracted"}
                    record["final_url"] = url
                    record["retrieved_characters"] = len(text)
                    return text[:max_chars]
        return {"error": "Too many redirects"}

    async def execute(self, **arguments) -> Any:
        call_id, started = uuid.uuid4().hex, time.time()
        key = self._key(arguments)
        cache_path = self.cache_dir / f"{key}.json" if self.cache_dir is not None else None
        record: dict[str, Any] = {
            "call_id": call_id, "run_id": self.run_id, "tool": self.name, "backend": self.backend,
            "arguments": arguments, "timestamp": started, "asof": self.asof,
            "blocked_hash": self.blocklist.digest, "cache_key": key, "cache_hit": False,
            "provider_called": False,
        }
        reservation = None
        settled = False
        try:
            self.ledger.check_deadline()
            reason = self._precheck(arguments)
            if reason:
                result = {"error": reason, "blocked": True}
                record.update(status="blocked", result=result)
                return result
            async with self._cache_lock(key):
                if cache_path is not None and cache_path.exists():
                    cached = json.loads(cache_path.read_text(encoding="utf-8"))
                    result = cached["result"]
                    record.update(cache_hit=True, status="success", result=result,
                                  cache_origin_call_id=cached["call_id"],
                                  cache_origin_timestamp=cached["timestamp"])
                    return result
                if self.name == "web_search":
                    reservation_id = f"search:{call_id}"
                    self.ledger.reserve(reservation_id, self.ledger.estimate_search(), "search")
                    reservation = reservation_id
                record["provider_called"] = True
                if self.name == "browser":
                    raw_result = await self._browser(arguments, record)
                else:
                    raw_result = await self.tool.execute(**arguments)
                record["raw_result"] = raw_result
                succeeded = not (isinstance(raw_result, dict) and raw_result.get("error"))
                if reservation is not None:
                    # An API success establishes a call count, not a verified monetary bill.
                    self.ledger.settle(reservation, None, {
                        "provider_call_succeeded": succeeded, "backend": self.backend,
                        "estimated_cost_cny": self.ledger.estimate_search(),
                        "cost_basis": "configured_conservative_upper_estimate",
                    })
                    settled = True
                result, removed = self._filter(raw_result)
                succeeded = not (isinstance(result, dict) and result.get("error"))
                record.update(result=result, removed_sources=removed, status="success" if succeeded else "failed")
                if succeeded and cache_path is not None:
                    cache_data = {"call_id": call_id, "timestamp": started, "key": key, "result": result,
                                  "backend": self.backend, "asof": self.asof, "blocked_hash": self.blocklist.digest,
                                  "final_url": record.get("final_url"), "accesses": record.get("accesses", [])}
                    temporary = cache_path.with_suffix(f".{call_id}.tmp")
                    temporary.write_text(json.dumps(cache_data, ensure_ascii=False), encoding="utf-8")
                    os.replace(temporary, cache_path)
                return result
        except asyncio.CancelledError:
            record.update(status="cancelled", error="Tool call cancelled")
            raise
        except Exception as error:
            result = {"error": f"{type(error).__name__}: {error}", "results": [], "papers": []}
            record.update(status="failed", result=result)
            return result
        finally:
            if reservation is not None and not settled:
                self.ledger.settle(reservation, None, {"provider_call_succeeded": False,
                                                     "cost_basis": "unknown_after_failure"})
            record["elapsed_seconds"] = time.time() - started
            self._append_log(record)


class _NoRedirectGitHubReader(GitHubReaderTool):
    """A moved repository must be searched again; never silently follow its redirect."""

    async def _get_json(self, session, path: str, optional: bool = False):
        async with session.get(f"{self.base_url}{path}", allow_redirects=False) as response:
            if optional and response.status == 404:
                return {}
            if response.status != 200:
                return {"error": f"GitHub HTTP {response.status}; redirects are disabled"}
            result = await response.json(content_type=None)
            return result if isinstance(result, dict) else {"error": "Invalid GitHub response"}


class _ScopedWebSearch(WebSearchTool):
    """Use the existing backend parser with one session per original provider call."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._experiment_session = ContextVar(f"search_session_{id(self)}")

    def _get_session(self):
        return self._experiment_session.get()

    async def execute(self, query: str, top_n: int = 5):
        async with aiohttp.ClientSession(headers={"Accept-Encoding": "gzip, deflate"}) as session:
            token = self._experiment_session.set(session)
            try:
                return await super().execute(query=query, top_n=top_n)
            finally:
                self._experiment_session.reset(token)


def build_experiment_tools(
    *, ledger: BudgetLedger, blocked: dict[str, Any] | None = None,
    cache_dir: str | Path | None = None, access_log: str | Path | None = None,
    asof: str = "", run_id: str = "", search_backend: str = "bocha",
) -> list[GuardedTool]:
    if search_backend != "bocha":
        raise ValueError("This experiment factory uses the existing Bocha backend only")
    tools = [_ScopedWebSearch(backend=search_backend), BrowserTool(), ArxivReaderTool(),
             _NoRedirectGitHubReader(), CalculatorTool()]
    return [GuardedTool(tool, ledger=ledger, blocked=blocked, cache_dir=cache_dir,
                        access_log=access_log, asof=asof, run_id=run_id) for tool in tools]
