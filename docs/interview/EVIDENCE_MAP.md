# 简历—实现—验证对应表

整理：2026-11-27。本表记录可以现场打开的证据，不把配置开关、测试通过或计划中的实验当作实际效果。

| 简历主张 | 实现入口 | 验证文件或记录 | 当前边界 |
|---|---|---|---|
| DAG依赖分层调度 | [dag.py](../../src/planner/dag.py)、[orchestrator.py](../../src/orchestrator/orchestrator.py) | [test_agent_evidence_flow.py](../../tests/test_agent_evidence_flow.py)、[test_orchestrator_integration.py](../../tests/test_orchestrator_integration.py) | 代码有并发能力，历史正式运行子任务并发1 |
| 9状态、重规划、部分报告降级 | [schemas.py](../../src/orchestrator/schemas.py)、[orchestrator.py](../../src/orchestrator/orchestrator.py) | [test_overnight_benchmark.py](../../tests/test_overnight_benchmark.py)中的`test_partial_global_timeout_is_not_a_success`；历史`oss_003/full_stack`超时记录 | 测试验证失败识别与统计，不证明硬截止或取消远端计费 |
| Source–Claim–Evidence | [schemas.py](../../src/evidence/schemas.py)、[extractor.py](../../src/evidence/extractor.py)、[verifier.py](../../src/evidence/verifier.py) | [test_evidence.py](../../tests/test_evidence.py)、[test_agent_evidence_flow.py](../../tests/test_agent_evidence_flow.py) | 内部词项/数字规则不等于语义事实真值 |
| 同URL正文保留、排除工具错误 | [extractor.py](../../src/evidence/extractor.py)的`normalize_sources`、`merge_source_records` | [test_evidence_revision.py](../../tests/test_evidence_revision.py)中的正文替换与错误观察测试 | 仍是静态网页提取；有效正文不代表内容一定真实 |
| Markdown表格事实参与核验 | [extractor.py](../../src/evidence/extractor.py)的`_expand_markdown_tables` | [test_evidence_revision.py](../../tests/test_evidence_revision.py)中的列名与单元格引用测试 | 基础Markdown表格，不是PDF/OCR或所有复杂表格解析 |
| 局部引用映射到统一目录 | [summarizer.py](../../src/agents/summarizer.py)的`_remap_results` | [test_evidence_revision.py](../../tests/test_evidence_revision.py)中的两个局部S1回归 | 超出来源筛选范围的引用明确标缺失，不借用错误全局ID |
| 有界补充研究 | [workspace.py](../../src/research/workspace.py) | [test_workspace.py](../../tests/test_workspace.py) | 主要依据任务失败、来源数；未实现完整语义缺口和冲突驱动规划 |
| 多源工具 | [tools/](../../src/tools/) | [test_web_search.py](../../tests/test_web_search.py)、[test_github_reader.py](../../tests/test_github_reader.py) | 具体联网可用性由运行日志确认；测试中使用mock |
| SQLite证据保存 | [store.py](../../src/evidence/store.py) | [test_evidence.py](../../tests/test_evidence.py)的`test_evidence_store_round_trip` | 保存报告证据，不是完整用户知识库 |
| 进程内来源索引、去重 | [evidence_memory.py](../../src/memory/evidence_memory.py) | [test_quality_control.py](../../tests/test_quality_control.py) | 哈希向量/NumPy索引，未与SQLite构成持久化向量库 |
| 三级上下文筛选 | [context.py](../../src/compressor/context.py) | [test_quality_control.py](../../tests/test_quality_control.py) | 哈希词项向量、TextRank近似；不能承诺所有条件保留 |
| 压缩接线与合成输入快照 | [summarizer.py](../../src/agents/summarizer.py) | [test_evidence_revision.py](../../tests/test_evidence_revision.py)中的替换原文、快照、异步调用和工具恢复测试 | 功能已修；真实token收益与质量变化必须以新run验收 |
| 四系统与without模块对照入口 | [run_tech_benchmark.py](../../scripts/run_tech_benchmark.py) | [test_overnight_benchmark.py](../../tests/test_overnight_benchmark.py)、[test_benchmark_summary_revision.py](../../tests/test_benchmark_summary_revision.py) | 四系统是阶梯对照；without开关存在不等于已经完成各模块实验 |
| 指标空值与失败消费统计 | [claim_metrics.py](../../evaluation/metrics/claim_metrics.py)、[run_tech_benchmark.py](../../scripts/run_tech_benchmark.py) | [test_evidence_revision.py](../../tests/test_evidence_revision.py)、[test_benchmark_summary_revision.py](../../tests/test_benchmark_summary_revision.py) | 已知usage全计；远端未返回usage的失败消费仍只能标缺失 |

## 历史结果在哪里

本地历史原始文件为 `outputs/01_techresearch_7b/results.jsonl`、`summary.json`，逐题文本在其 `comparison/`。对应Git commit为 `e81ccf3`。它们没有被本轮修改，不应把重新聚合的规则分覆盖为“历史原结果”。

历史模型和价格以record字段为准。没有完整usage或价格时，不写精确金额；失败计入总开销，成功条件下的质量与所有尝试完成率分别报告。

`outputs/`被Git忽略。对外分享时，应将经过脱敏的少量样本与运行摘要放进示例目录；不能假设别人克隆后能看到本机日志。

## 三组实验的当前证据

最终指标与绘图唯一数据源为 [results.md](../../results.md)，其中目标值尚待验证。以下保存历史实测，互不覆盖：

| 实验 | 原始证据 | 状态与边界 |
|---|---|---|
| 7B技术集四系统 | [历史评测](../../outputs/01_techresearch_7b/EVALUATION_REPORT.md) | 120条运行、119份成功报告；不能宣称质量正提升 |
| 27B DRB-II | [完整rubric结果](../../outputs/02_drb2_rubric_27b/results/RESULTS.md) | 120份报告，7,956条rubric判齐；不是官方榜单分 |
| 固定证据压缩 | [完整压缩结果](../../outputs/03_context_compression_27b/run/results/COMPRESSION_FINAL.md) | 10对全部评测，输入节省20.39%，事实质量下降 |

公开集模型revision为 `e3a700906e6a73ba4290b1873dc2ba8198527ab5`，数据revision为 `7c7a9a8cda9dad4e6728f4d6a89bb04541feb222`。来源运行的相关原始文件迁入DRB-II目录 `source_run/`，迁移映射与SHA256见 [清理清单](../../outputs/cleanup_manifest_20261127.json)。所有自动判分尚未经人工一致性复核。
