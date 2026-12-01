"""
合成 Agent (SummarizerAgent)

将多个 SubTask 的执行结果合成为结构化的研究报告。
区别于 ResearcherAgent 的多轮 tool-calling，Summarizer 是单轮长上下文生成任务：
  - 把所有子结果按置信度排序后拼接为上下文
  - 调用 LLM 一次性生成 Markdown 格式报告
  - 提取引用来源，计算整体置信度
"""
from __future__ import annotations

import asyncio
import inspect
import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .base_agent import BaseAgent
from ..compressor import EvidencePreservingCompressor
from ..evidence.extractor import EvidencePipeline, merge_source_records
from ..evidence.schemas import Source
from ..orchestrator.schemas import SubTask, AgentResult, AgentStatus, ResearchReport
from ..utils.tracing import trace_agent


__all__ = ["SummarizerAgent"]


class SummarizerAgent(BaseAgent):
    """合成 Agent：将子任务结果合成为最终研究报告。

    Attributes:
        max_output_tokens: 报告生成的最大 token 数（通过 policy.max_tokens 控制）。
    """

    def __init__(self, name: str, policy, tools: list | None = None) -> None:
        super().__init__(name, policy, tools)
        self.evidence_pipeline = EvidencePipeline()

    @trace_agent(name="summarizer.run", tags=["agent", "summarizer"])
    async def run(self, task: SubTask, context: dict) -> AgentResult:
        """执行合成任务。

        Args:
            task: 通常是一个特殊的 "synthesize" 类型任务。
            context: 全局上下文，必须包含 "results" 和 "query" 键。
                results: list[AgentResult]
                query: str 原始研究问题

        Returns:
            AgentResult，output 字段为 ResearchReport 实例。
        """
        query = context.get("query", "")
        results: list[AgentResult] = context.get("results", [])

        if not results:
            report = ResearchReport(
                query=query,
                content="No sub-task results available to synthesize.",
                confidence=0.0,
            )
            return AgentResult(
                task_id=task.task_id,
                status=AgentStatus.FAILED,
                output=report,
                trajectory=[],
                token_usage=0,
                confidence=0.0,
            )

        # 构建 synthesis prompt
        sources = self._collect_sources(results)
        normalized_results = self._remap_results(results, sources)
        raw_context = "\n".join(str(result.output) for result in normalized_results)
        compressed_context = ""
        compression_metrics: dict[str, Any] = {}
        if context.get("compressed_context"):
            # The orchestrator's earlier compression used task-local source
            # IDs. Recompute from the mapped text so S1 cannot mean two URLs.
            ratio = float(context.get("compression_target_ratio", 0.65))
            compression = EvidencePreservingCompressor().compress(
                raw_context,
                claims=[claim for result in normalized_results for claim in result.claims],
                max_chars=max(1, int(len(raw_context) * ratio)),
            )
            compressed_context = compression.text
            compression_metrics = compression.metrics()
        prompt = self._build_synthesis_prompt(
            query,
            normalized_results,
            sources,
            compressed_context=compressed_context,
            memory_context=context.get("memory_context", []),
            general_domain=bool(context.get("general_domain", False)),
        )
        messages = [
            {"role": "system", "content": self._system_prompt(general_domain=bool(context.get("general_domain", False)))},
            {"role": "user", "content": prompt},
        ]
        snapshot_dir = context.get("snapshot_dir")
        if snapshot_dir:
            self._write_snapshot(snapshot_dir, "synthesis_input.json", {
                "query": query,
                "sources": sources,
                "raw_uncompressed_context": raw_context,
                "compressed_context": compressed_context,
                "compression_target_ratio": float(context.get("compression_target_ratio", 0.65)),
                "evidence_verification_enabled": self.evidence_pipeline.verify,
                "general_domain": bool(context.get("general_domain", False)),
                "results": [
                    {"task_id": result.task_id, "status": result.status.value,
                     "output": str(result.output), "sources": result.sources,
                     "claims": result.claims, "confidence": result.confidence}
                    for result in normalized_results
                ],
                "messages": messages,
            })

        try:
            response = await asyncio.to_thread(self._call_without_tools, messages)
        except Exception as e:
            if snapshot_dir:
                self._write_snapshot(snapshot_dir, "synthesis_output.json", {"error": str(e), "usage": None})
            return AgentResult(
                task_id=task.task_id,
                status=AgentStatus.FAILED,
                output=f"Synthesis failed: {type(e).__name__}: {e}",
                trajectory=[{"error": str(e)}],
                token_usage=0,
                confidence=0.0,
            )

        content = response.get("content", "") or ""
        token_usage = int(response.get("usage", {}).get("total_tokens", len(content) // 3))
        if snapshot_dir:
            self._write_snapshot(snapshot_dir, "synthesis_output.json", {
                "content": content, "usage": response.get("usage"), "error": None,
            })

        # 解析报告内容，提取来源和置信度
        report = self._parse_report(query, content, results, sources)
        report.runtime_metrics.update(compression_metrics)
        report.runtime_metrics["synthesis_usage"] = response.get("usage")
        report.runtime_metrics["synthesis_finish_reason"] = response.get("finish_reason")
        report.runtime_metrics["synthesis_status"] = "completed" if content.strip() and response.get("finish_reason") != "length" else "incomplete"

        return AgentResult(
            task_id=task.task_id,
            status=AgentStatus.SUCCESS,
            output=report,
            trajectory=[{"role": "assistant", "content": content}],
            token_usage=token_usage,
            confidence=report.confidence,
        )

    def _call_without_tools(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        # The experiment client keeps tools in task-local state and supports
        # a request override. Use it without modifying any shared attributes.
        if "tools" in inspect.signature(self.policy).parameters:
            return self.policy(messages, tools=None)
        old_tools = getattr(self.policy, "tools", None)
        try:
            self.policy.tools = None
            return self.policy(messages)
        finally:
            self.policy.tools = old_tools

    @staticmethod
    def _write_snapshot(directory: str | Path, name: str, payload: dict[str, Any]) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _system_prompt(self, general_domain: bool = False) -> str:
        domain_instruction = (
            "You are a research report synthesis assistant. Follow the user's domain, language, and requested structure. "
            if general_domain else
            "You are the synthesis component of an AI technology intelligence system. "
            "Write a concise but complete Markdown report for AI, software systems, or open-source technology research. "
        )
        return (
            domain_instruction
            + "Every factual or quantitative claim must cite one or more evidence catalog IDs such as [S1]. "
            "Never create a source ID that is not in the catalog. Distinguish verified facts, analysis, and uncertainty. "
            "When evidence conflicts, describe the conflict instead of silently choosing a side. "
            "Report length must follow available evidence; do not pad the answer to a fixed length."
        )

    def _build_synthesis_prompt(
        self,
        query: str,
        results: list[AgentResult],
        sources: list[dict[str, Any]],
        compressed_context: str = "",
        memory_context: list[dict[str, Any]] | None = None,
        general_domain: bool = False,
    ) -> str:
        """构建合成 prompt，按置信度降序排列结果。"""
        sorted_results = sorted(self._remap_results(results, sources), key=lambda r: r.confidence, reverse=True)
        parts = [f"# Research Question\n{query}\n"]
        if compressed_context:
            parts.append(
                "\n# Compressed Evidence Context\n"
                "The following context was selected by the evidence-preserving compressor. "
                "Keep cited evidence and do not infer unsupported facts.\n"
                f"{compressed_context}\n"
            )
        else:
            parts.append(f"# Sub-task Results ({len(results)} total)\n")
            for i, r in enumerate(sorted_results, 1):
                status_icon = "✓" if r.status == AgentStatus.SUCCESS else "✗"
                parts.append(
                    f"## Result {i} [{status_icon}] (confidence: {r.confidence:.2f})\n"
                    f"Task: {r.task_id}\n"
                    f"Output:\n{r.output}\n"
                )

        if memory_context:
            parts.append("\n# Reusable Evidence Memory\n")
            for item in memory_context:
                parts.append(
                    f"- {item.get('title') or 'Untitled'}: "
                    f"{item.get('quote') or item.get('snippet', '')[:500]}\n"
                )

        parts.append(f"\n# Evidence Catalog ({len(sources)} sources)\n")
        for source in sources:
            parts.append(
                f"[{source['source_id']}] {source.get('title') or 'Untitled'}\n"
                f"URL: {source.get('url', '')}\n"
                f"Type: {source.get('source_type', 'unknown')} | Quality: {source.get('quality_score', 0):.2f}\n"
                f"Evidence excerpt: {(source.get('quote') or source.get('snippet', ''))[:1200]}\n"
            )

        evidence_instruction = (
            "8. EVIDENCE-FIRST MODE: draft factual claims only from an exact catalog excerpt. "
            "If no excerpt directly supports a claim, omit it or mark it as unresolved. "
            "Recommendations must be explicitly labeled as analysis, not fact.\n"
            if self.evidence_pipeline.verify else ""
        )
        structure_instruction = (
            "2. Follow the scope, language, and structure requested in the research question.\n"
            if general_domain else
            "2. Use this structure: Executive Summary → Scope/As-of Date → Key Findings → Technical Comparison → Risks/Unknowns → Recommendation.\n"
        )
        parts.append(
            "\n# Instructions\n"
            "1. Directly write the report; do not describe a future plan.\n"
            + structure_instruction
            + "3. Put [S#] immediately after every factual, quantitative, version, performance, or ecosystem claim.\n"
            "4. Use only evidence catalog IDs. Explicitly state evidence insufficiency in the requested language.\n"
            "5. Explain source conflicts and avoid converting inference into fact.\n"
            "6. Include a comparison table only when useful for the research question.\n"
            "7. End with a short confidence and limitations section.\n"
            + evidence_instruction
        )
        return "\n".join(parts)

    @staticmethod
    def _remap_results(results: list[AgentResult], sources: list[dict[str, Any]]) -> list[AgentResult]:
        catalog = {str(source.get("url") or source.get("content_hash") or ""): source for source in sources}
        remapped: list[AgentResult] = []
        for result in results:
            mapping: dict[str, str] = {}
            mapped_sources: list[dict[str, Any]] = []
            for source in result.sources:
                target = catalog.get(str(source.get("url") or source.get("content_hash") or ""))
                if target:
                    mapping[str(source.get("source_id", "")).upper()] = target["source_id"]
                    mapped_sources.append(dict(target))

            def rewrite(text: str) -> str:
                return re.sub(
                    r"\[(S\d+)\]",
                    lambda match: f"[{mapping[match.group(1).upper()]}]" if match.group(1).upper() in mapping else "[source unavailable]",
                    text, flags=re.I,
                )

            claims = [
                {**claim, "statement": rewrite(str(claim.get("statement", ""))),
                 "citations": list(dict.fromkeys(mapping[sid.upper()] for sid in claim.get("citations", []) if sid.upper() in mapping)),
                 "evidence": [
                     {**span, "source_id": mapping[str(span.get("source_id", "")).upper()]}
                     for span in claim.get("evidence", [])
                     if str(span.get("source_id", "")).upper() in mapping
                 ]}
                for claim in result.claims
            ]
            remapped.append(replace(result, output=rewrite(str(result.output)), sources=mapped_sources, claims=claims))
        return remapped

    def _parse_report(
        self,
        query: str,
        content: str,
        results: list[AgentResult],
        sources: list[dict[str, Any]],
    ) -> ResearchReport:
        """从 LLM 输出中解析 ResearchReport，并基于子任务成功率校准置信度。"""
        # 基于子任务成功率和可验证证据计算置信度，避免依赖模型自评。
        total = len(results)
        success = sum(1 for r in results if r.status == AgentStatus.SUCCESS)
        success_rate = success / max(total, 1)

        claims, evidence_metrics = self.evidence_pipeline.refresh(content, sources)
        content = self.evidence_pipeline.annotate_citations(content, claims)
        evidence_confidence = float(evidence_metrics.get("citation_entailment", 0.0))
        citation_coverage = float(evidence_metrics.get("citation_coverage", 0.0))
        confidence = round(
            max(0.0, min(1.0, 0.4 * success_rate + 0.4 * evidence_confidence + 0.2 * citation_coverage)),
            3,
        )

        # 统计实际工具调用次数（遍历所有子任务的 trajectory）
        num_searches = sum(
            len([t for t in r.trajectory if t.get("role") == "tool"])
            for r in results
        )

        return ResearchReport(
            query=query,
            content=content,
            sources=sources,
            confidence=confidence,
            num_searches=num_searches,
            claims=claims,
            evidence_metrics=evidence_metrics,
        )

    @staticmethod
    def _collect_sources(results: list[AgentResult]) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []
        positions: dict[str, int] = {}
        for result in results:
            if result.status != AgentStatus.SUCCESS:
                continue
            for raw in result.sources:
                source = dict(raw)
                key = str(source.get("url") or source.get("content_hash") or "")
                if not key:
                    continue
                if key in positions:
                    index = positions[key]
                    candidates[index] = Source.from_dict(merge_source_records(candidates[index], source)).to_dict()
                    continue
                positions[key] = len(candidates)
                source.setdefault("quote", source.get("snippet", ""))
                source.setdefault("snippet", source.get("quote", ""))
                source["task_id"] = result.task_id
                candidates.append(source)
        ranked = sorted(candidates, key=lambda item: float(item.get("quality_score", 0.0)), reverse=True)
        unique: list[dict[str, Any]] = []
        per_host: dict[str, int] = {}

        def add_source(source: dict[str, Any]) -> bool:
            host = (urlparse(str(source.get("url", ""))).hostname or "").lower()
            if per_host.get(host, 0) >= 3 or source in unique:
                return False
            unique.append(source)
            per_host[host] = per_host.get(host, 0) + 1
            return len(unique) >= 12

        for source in ranked:
            excerpt = str(source.get("quote") or source.get("snippet", "")).strip()
            if len(excerpt) >= 40 and add_source(source):
                break
        if len(unique) < 12:
            for source in ranked:
                if add_source(source):
                    break
        for index, source in enumerate(unique, 1):
            source["source_id"] = f"S{index}"
        return unique
