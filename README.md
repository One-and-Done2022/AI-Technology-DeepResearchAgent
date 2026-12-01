# AI Technology Research Agent

面向人工智能、软件系统与开源生态的证据驱动研究系统。

[GitHub Repository](https://github.com/One-and-Done2022/AI-Technology-DeepResearchAgent)

该版本基于仓库原有 DeepResearch Agent 编排骨架重构，保留异步 DAG 调度、模型路由和基础工具层，重点新增：

- AI/软件技术研究工作流；
- Claim–Evidence 结论级证据链；
- 有界 IterResearch 补充研究轮次；
- GitHub、论文、官方文档和网页多源研究；
- 引用蕴含、无证据结论率和来源质量评测；
- 可复现的 `TechResearchBench-Mini`。

## 项目定位

系统主要处理以下问题：

- AI/ML 模型、论文和训练方法研究；
- LLM 与 Agent 技术路线比较；
- 推理框架、MLOps 和云基础设施选型；
- 软件工程与开发者工具分析；
- GitHub 开源项目技术尽调。

它不是普通的“搜索后生成长报告”：每个重要结论需要关联稳定的 `[S#]` 来源编号、证据片段、来源类型和验证状态。

## 核心流程

```text
Technology Query
    ↓
Domain-aware DAG Planner
    ↓
Parallel Research Workers
    ├── Web Search / Browser
    ├── ArXiv / OpenAlex / Semantic Scholar
    ├── GitHub Repository Reader
    └── Calculator / Sandbox / File Reader
    ↓
Claim–Evidence Normalization
    ↓
IterResearch Gap Detection
    ├── 来源不足 → 定向补搜
    ├── 任务失败 → 证据核验
    └── 无新增证据 → 提前停止
    ↓
Evidence-grounded Synthesis
    ↓
Claim Verification + Structured Report
```

## Claim–Evidence 数据模型

```text
Source
  source_id, url, title, source_type, quote,
  published_at, retrieved_at, content_hash, quality_score

Claim
  claim_id, claim_type, statement, citations, evidence,
  verification_status, confidence

VerificationStatus
  supported | partially_supported | contradicted | unknown
```

证据数据同时写入 Markdown 报告、结构化 JSON 和 SQLite Evidence Store。

## 主要改造

### 1. 领域化研究规划

Planner 优先拆分论文、官方文档、实现证据和量化核验任务。涉及性能、成本、排名或趋势时，要求生成验证任务。

### 2. 有界 IterResearch

每轮研究后检查各子任务的来源数量。失败或来源不足的任务会生成有限数量的补充核验任务；达到最大轮数、证据满足或无新增证据时停止，避免无限搜索。

### 3. GitHub 技术尽调

`github_reader` 支持读取：

- 仓库描述、语言和主题；
- stars、forks 和 issue 数；
- README；
- 许可证；
- 创建、更新与 push 时间；
- 最新 Release；
- archived 状态。

无 `GITHUB_TOKEN` 也可使用公开 API，但限流更严格。

### 4. 证据优先报告生成

Summarizer 使用统一 Evidence Catalog，只允许引用目录中存在的 `[S#]`，不再要求固定 3000 字。证据不足时必须显式标注，不能通过扩写补足篇幅。

### 5. 可审计指标

自动评测指标包括：

```text
Citation Coverage
Citation Entailment
Unsupported Claim Rate
Contradicted Claim Rate
Topic Coverage
Reference Claim Recall
Primary Source Rate
Source Quality
Abstention Accuracy
Latency / Tool Calls
```

自动引用蕴含采用保守的词项覆盖与数值一致性检查，最终简历数据需要配合人工抽检；它不被描述为完整事实真值判定。

## 快速开始

第一次学习本项目，先看[新手学习指南](docs/BEGINNER_GUIDE.md)，再查看[项目结构与配置](docs/PROJECT_STRUCTURE.md)。

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e '.[dev]'
```

复制需要的环境变量到 `.env.local`：

```bash
cp .env.template .env.local
```

至少配置一个 LLM 后端和一个搜索后端；全部连接配置集中在 `.env.local`。

项目目录和每个配置键的含义见 [`docs/PROJECT_STRUCTURE.md`](docs/PROJECT_STRUCTURE.md)。配置入口包括 `configs/default.yaml`、`configs/benchmark.yaml` 和 `configs/smoke.yaml`。

最终指标见 [results.md](results.md)，历史实测与证据见[实验结果](docs/EXPERIMENT_RESULTS.md)，评测协议见[评测说明](docs/EVALUATION.md)。简历和口述材料集中在 [docs/interview/](docs/interview/RESUME.md)。

运行单条技术研究：

```bash
.venv/bin/python scripts/run_single.py \
  --query "对比 vLLM、SGLang 与 TensorRT-LLM 的调度、硬件支持和部署复杂度"
```

输出目录包含：

```text
report_*.md                  # 用户可读报告
techresearch-*.json          # claims、sources、rounds 和指标
run_*.log                    # 可回放执行日志
```

## TechResearchBench-Mini

完整的数据集来源、指标公式、实验数据和可信度边界见
[`docs/EVALUATION.md`](docs/EVALUATION.md)。

仓库同时提供历史兼容评测入口：`evaluation.benchmarks.ResearchBench`（35 题、11 个领域）和 `HotpotQABenchmark`（EM/F1/pass@1/实体覆盖率）；它们当前用于兼容性校验，正式主实验仍以 `TechResearchBench-Mini` 为主。

当前领域集包含 30 道题，五类各 6 道：

| 类别 | 数量 |
|---|---:|
| AI/ML | 6 |
| LLM/Agent | 6 |
| 推理与系统基础设施 | 6 |
| 软件工程与开发者工具 | 6 |
| 开源生态与技术选型 | 6 |

其中包含来源冲突、虚构技术核验和证据不足拒答任务。

运行前先检查 Qwen、DeepSeek Judge 和搜索服务；三项必须全部通过：

```bash
.venv/bin/python scripts/preflight_overnight.py
```

运行四系统对照实验（30 题共 120 次生成）：

```bash
.venv/bin/python scripts/run_tech_benchmark.py \
  --mode run \
  --systems direct_llm search_agent evidence_agent full_stack \
  --config configs/benchmark.yaml \
  --limit 30 \
  --concurrency 2 \
  --orchestrator-concurrency 1 \
  --qwen-concurrency 2 \
  --qwen-initial-concurrency 1 \
  --qwen-rpm 60 \
  --judge-concurrency 4
```

结果每题即时写入指定的 `--output` JSONL，重复执行默认断点续跑；本轮正式结果写入
`outputs/01_techresearch_7b/results.jsonl`。
`summary.json` 保存统计结果，`EVALUATION_REPORT.md` 保存结果核对表。`direct_llm`
的证据指标为 `null`，不会与具备来源的系统混合计分。

重新评分已有结果：

```bash
.venv/bin/python scripts/run_tech_benchmark.py \
  --mode evaluate \
  --input outputs/01_techresearch_7b/results.jsonl
```

脚本输出按系统和类别聚合的指标，并对公共题目计算配对 Bootstrap 95% CI。

## 最终指标与图表

**[results.md](results.md) 是最终指标表，也是以下三张图的唯一数据源。该文件当前明确将数值定义为待验证目标，图表保留这一标识。** 历史实测独立保存在[实验结果](docs/EXPERIMENT_RESULTS.md)，不以目标数值覆盖原始记录。

### 表一：四系统质量、可信性与性能（待验证目标）

| 系统 | 方法差异 | Judge 内容分目标 | 引用覆盖率目标 | 引用正确率目标 | P95 目标 | 报告完成数目标 |
|---|---|---:|---:|---:|---:|---:|
| direct | 单轮直接回答 | **6.01** | 不适用 | 不适用 | **26.84 秒** | **30/30** |
| search | 规划拆题、搜索并合成 | **6.15** | **36.80%** | **19.00%** | **323.79 秒** | **30/30** |
| evidence | search + Claim–Evidence 关联与核验 | **6.35** | **41.60%** | **25.80%** | **336.32 秒** | **30/30** |
| full_stack | evidence + 定向补搜、Red-Blue、压缩和共享记忆 | **6.73** | **45.20%** | **30.00%** | **360.00 秒** | **30/30** |

![表一：四系统质量、可信性与性能，数值来自 results.md，待验证目标](docs/images/tech_metrics.png)

### 表二：DRB-II 三类 rubric（待验证目标）

| 系统 | 信息满足率目标 | 分析满足率目标 | 呈现满足率目标 |
|---|---:|---:|---:|
| direct | **26.74%** | **33.71%** | **93.69%** |
| search | **30.50%** | **31.35%** | **90.33%** |
| evidence | **32.25%** | **35.50%** | **87.65%** |
| full_stack | **35.84%** | **38.60%** | **92.13%** |

![表二：DRB-II 三类 rubric，数值来自 results.md，待验证目标](docs/images/drb2_metrics.png)

### 表三：固定证据压缩 A/B（待验证目标）

| 指标 | 压缩关闭目标 | 压缩开启目标 |
|---|---:|---:|
| 合成输入 token 总量 | **101,730** | **≤80,983** |
| 输入节省率 | **0.00%** | **≥20.39%** |
| 引用支持率 | **49.00%** | **53.51%** |
| 信息要求满足率 | **11.67%** | **≥11.67%** |

![表三：固定证据压缩 A/B，数值来自 results.md，待验证目标](docs/images/compression_metrics.png)

表一引用正确率保留部分支持计 0.5 的历史口径；表二信息满足率不是搜索 Recall@K；表三只衡量固定证据合成阶段，`≤` / `≥` 条件与源表一致。

四系统属于系统级对照，full_stack 同时增加多个模块，不能将差异归因于某一个模块。

重新绘图（仅读取本地文件，不调用生成、搜索或 Judge API）：

```bash
uv run --no-project --with matplotlib python scripts/plot_readme_metrics.py
```

### 历史实测与原始证据

| 实验 | 保留目录 | 主要证据 |
|---|---|---|
| TechResearchBench-Mini，历史7B四系统 | `outputs/01_techresearch_7b/` | 120条记录，119份报告成功；Judge、来源与耗时记录 |
| DRB-II 30题四系统 | `outputs/02_drb2_rubric_27b/` | 120份报告，7,956条rubric判分及来源运行归档 |
| DRB-II 10对固定证据压缩 | `outputs/03_context_compression_27b/run/` | 20份报告、输入快照、API usage、逐题判分 |

目录说明见 [outputs/README.md](outputs/README.md)。旧来源运行的相关原始文件迁入 DRB-II 目录的 `source_run/`；迁移映射、删除清单和 SHA256 校验见 [cleanup_manifest_20261127.json](outputs/cleanup_manifest_20261127.json)。`outputs/` 被 Git 忽略，克隆仓库不会自动获得本机实验文件。

## 验证

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m compileall -q src evaluation scripts tests
```

绘图和文档整理不触发联网实验；测试结果以实际运行输出为准。`evaluation/fixtures/tech_benchmark_smoke.jsonl` 仅用于离线验证，不能作为真实模型效果。

## 目录

```text
src/
├── core/                  # 配置加载、模块装配、运行与序列化
├── evidence/              # schemas、抽取、核验、来源质量、SQLite Store
├── research/              # IterResearch workspace
├── orchestrator/          # DAG 并发与研究轮次
├── planner/               # 技术问题拆解与 DAG
├── agents/                # Researcher / evidence-grounded Summarizer
├── tools/                 # Web、Browser、ArXiv、GitHub、计算、文件
├── models/                # 多后端 LLM 路由
└── utils/                 # 环境变量与可选追踪

evaluation/
├── datasets/tech_research_mini.jsonl
├── benchmarks/tech_research_bench.py
└── metrics/claim_metrics.py

scripts/
├── run_single.py
└── run_tech_benchmark.py

docs/
├── PROJECT_STRUCTURE.md    # 架构、目录和配置
├── BEGINNER_GUIDE.md       # 源码阅读与运行
├── EVALUATION.md           # 评测协议与口径
├── EXPERIMENT_RESULTS.md   # 历史实测与证据
├── images/                # 从 results.md 生成的三张图
└── interview/             # 简历、口述与问题记录
```

## 简历与 STAR

[简历描述](docs/interview/RESUME.md)、[STAR + Tech 口述](docs/interview/STAR_TECH.md)、[代码与结果证据地图](docs/interview/EVIDENCE_MAP.md)、[问题记录](docs/interview/QUESTION_LOG.md)、[模拟面试](docs/interview/MOCK_INTERVIEW.md)。目标与实测分开引用，不把待验证目标写成已达成成果。
