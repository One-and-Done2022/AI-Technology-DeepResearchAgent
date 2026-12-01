# 新手学习指南：从一次请求读懂整个项目

核对日期：2026-10-08。本文以当前工作区代码为准，不以旧简历中的能力描述为准。

配套阅读：[项目结构](PROJECT_STRUCTURE.md)提供目录与配置参考，[评测协议](EVALUATION.md)解释三组实验；最终指标见 [results.md](../results.md)，历史实测见 [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md)。

## 1. 先理解：这个程序在做什么

用户提出一个技术研究问题。程序先让模型拆解问题，再调度研究任务。研究员通过工具找资料，保留来源，将结论整理成 Claim，最后合成报告并核验引用。

它并没有训练一个新的大模型：当前主要工作是调用模型 API、编排工具和研究流程、管理证据，以及评测产物。多 Agent 也不意味着每个 Agent 都用不同模型；同一个模型可以扮演规划、研究和合成角色。

先记住六个词：

| 词 | 在本项目中的意思 | 从哪里开始读 |
|---|---|---|
| Policy | 可调用的模型客户端；输入 messages，返回 content/tool_calls/usage | `src/models/vllm_policy.py` |
| Task | 一个待执行的搜索、分析或核验子问题 | `src/orchestrator/schemas.py` |
| DAG | 子任务的依赖图；先完成依赖才能执行下游 | `src/planner/dag.py` |
| Agent | 包装模型、提示词、工具循环和输出格式的对象 | `src/agents/researcher.py` |
| Source | 有 URL、标题和摘录的资料 | `src/evidence/schemas.py` |
| Claim / EvidenceSpan | 可验证结论 / 与结论关联的来源片段 | `src/evidence/schemas.py` |

例子：

```text
问题：vLLM 为什么能改善推理显存使用？
Task：找 PagedAttention 原论文
Source：论文 URL、标题、摘录
Claim：PagedAttention 使用分页方式管理 KV Cache
EvidenceSpan：支持这一句的原文片段及来源定位
报告：说明机制、适用条件、未知项，并引用 [S1]
```

“出现引用标记”“词项与摘录重合”“真实被证据蕴含”是三件不同的事。

## 2. 预备知识：只学够读代码的部分

- Python：class、dataclass、Enum、dict/list、类型注解、异常、JSON/YAML。
- 异步：`async def`、`await`、`asyncio.gather`、`Semaphore`、`wait_for`、`to_thread`。
- 图：有向边、拓扑排序、环检测、依赖就绪。
- 模型调用：messages、工具 schema、tool_calls、上下文窗口、temperature、usage。
- 评测：样本、分母、基线、配对差值、置信区间。先理解含义，不急着推导统计公式。

`Semaphore` 控制同时执行多少任务；它不是 RPM 限流器。`to_thread` 把阻塞调用移到线程，并不代表请求自动取消或无限并发。不同限流层的作用要分别读。

## 3. 正确阅读顺序：不要从最大文件开始

### 第一步：理解输入与输出

读 `scripts/run_single.py` 的 `main()`：

```text
解析 --query / --config / --output_dir
→ load_config()
→ initialize_modules()
→ asyncio.run(run_research_report())
→ format_report()
→ save_report() + save_structured_report()
```

然后读 `src/orchestrator/schemas.py` 和 `src/evidence/schemas.py`。

验收：你能说明 `SubTask`、`AgentResult`、`ResearchReport`、`Source`、`Claim` 各自保存什么，为什么既输出 Markdown 又输出 JSON。

### 第二步：理解组装过程

读 `src/core/runner.py`：

- `load_config()`：读指定 YAML，未指定则用 `configs/default.yaml`；不是自动将三份 YAML 合并。
- `initialize_modules()`：创建模型客户端、Planner、EvidencePipeline、工具、AgentPool 和 Orchestrator。
- `run_research_report()`：把 YAML 转成 RunConfig，运行编排器并汇总 usage。
- `_create_tools_factory()`：工具注册表；决定真实工具或 mock 工具。

验收：画出“谁持有谁”的关系，并找出三个模型角色的配置。不要把模块初始化和模块实际启用混为一谈；有些对象总会创建，但是否执行由配置开关控制。

### 第三步：追踪一次研究请求

依次读：

1. `src/planner/planner.py`：模型返回计划，解析为任务和 DAG；异常输出如何 fallback。
2. `src/planner/dag.py`：依赖图合法性与拓扑层。
3. `src/orchestrator/orchestrator.py`：`run()`、`_do_planning()`、`_do_dispatching()`、`_do_collecting()`。
4. `src/orchestrator/agent_pool.py`：研究员实例的获取与复用。
5. `src/agents/researcher.py`：`run()` 和 `_execute_tool()`。
6. `src/agents/summarizer.py`：把子结果和 Evidence Catalog 合成报告。

实际主线：

```text
问题 → 计划 DAG → 分层执行 Researcher → 工具观察与子结果
                                    ↓
                         收集结果 / 检查是否补搜
                                    ↓
             Memory 写入与合成前压缩（开关控制）
                                    ↓
                  Summarizer → Red-Blue（开关控制）
                                    ↓
                       FINALIZING → 报告与证据存储
```

不要将这个图当成“所有模块永远顺序运行”。重规划、补搜、失败和超时会改变路径，精确顺序以编排方法为准。

验收：沿着一次工具调用找出模型发出的 `tool_calls`、工具执行结果、再次喂给模型的消息，以及最终 `AgentResult`。

### 第四步：理解证据链

依次读 `source_quality.py → extractor.py → verifier.py → store.py`：

- 来源归一化与去重；为什么同一 URL 可能出现多次。
- 原子 Claim 切分、类型识别和 `[S#]` 绑定。
- `supported / partially_supported / contradicted / unknown` 的判定。
- SQLite 保存结构化研究报告；数据库不是正文或事实真值的替代品。

当前内部 verifier 是词项覆盖和数字检查，不是训练好的 NLI 模型或全面事实核查。词面相近可能意思相反；数字不在摘录中也未必构成真正矛盾。

验收：构造“有支持 / 无引用 / 数字冲突”三条 Claim，说明当前代码如何判定，以及哪里可能误判。

### 第五步：理解研究控制与质量控制

| 模块 | 阅读重点 | 当前实现边界 |
|---|---|---|
| IterResearch | `src/research/workspace.py` 的 `assess()` | 当前主要由任务失败、来源数不足触发；有轮数和无进展停止条件，不等于已完整实现主题/冲突驱动研究 |
| Red-Blue | `src/adversarial/audit.py`，再读 `llm_loop.py` | 默认 benchmark 用确定性审计；LLM Red/Blue 为可选后端，二者不能混写为同一实验 |
| JSON fallback | `src/adversarial/json_fallback.py` | 解析成功不等于输出事实正确；85%→95% 需有专项数据证明 |
| Compressor | `src/compressor/context.py` | L1 为哈希词项向量，L2 为句子图近似，L3 保留引用句；不是预训练语义 Embedding；当前指标主要是字符减少比例 |
| Memory | `src/memory/evidence_memory.py` | 当前为进程内 NumPy 哈希向量、去重与检索；SQLite 位于 Evidence Store，不能宣称二者已实现统一持久化语义记忆/完善冲突消解 |

验收：回答“这个开关在哪启用、输入是什么、输出是什么、效果怎么测”。只会解释算法名称不够。

### 第六步：理解评测，最后才看分数

阅读顺序：

```text
evaluation/datasets/tech_research_mini.jsonl
→ evaluation/benchmarks/tech_research_bench.py
→ evaluation/metrics/claim_metrics.py
→ evaluation/judge.py
→ evaluation/metrics/stats.py
→ scripts/run_tech_benchmark.py
```

- 数据集：问题、主题、参考 Claim、允许/种子来源、可回答性。
- 规则指标：可复算，但覆盖率不是事实准确率；参考 Claim 未标注题的默认值会影响总均值。
- 外部 Judge：分别对内容和 Claim–Evidence 评分；也是自动判断，不是真值。
- 统计：同题差值 → Bootstrap CI 与 paired Cohen's dz。
- 工程指标：成功率、失败类型、延迟、usage、成本与断点恢复。

当前 A/B/C/D 是系统级递增比较；D 一次增加 IterResearch、Red-Blue、压缩和 Memory，不能单独证明这四个模块的效果。`replay_ablation.py` 是固定报告的后处理诊断，不是端到端因果收益证明。特别是 search 的 unknown 状态改成 supported，不代表正文因此变正确。

验收：逐项说出分子、分母、适用系统、评分来源、误判风险；能解释为何 direct 的 citation 指标为 N/A，而事实正确性仍然可以评估。

## 4. 先跑不花 API 费用的学习路径

在项目根目录执行：

```bash
cd /home/liuchenyang/deepresearch-agent
.venv/bin/python -m pytest -q tests/test_evidence.py tests/test_workspace.py
.venv/bin/python -m pytest -q tests/test_agent_evidence_flow.py tests/test_orchestrator_integration.py
.venv/bin/python -m pytest -q tests/test_quality_control.py tests/test_json_fallback.py
.venv/bin/python -m pytest -q tests/test_tech_benchmark.py tests/test_overnight_benchmark.py tests/test_legacy_benchmarks.py tests/test_replay_ablation.py
```

这些测试用 fake policy / mock tool 验证路径。学习时先打开测试里的 `PlannerPolicy`、`WorkerPolicy`、`SummarizerPolicy`，再读生产代码，会容易很多。测试通过不等于线上 API 可用。

想离线查看已有实验的聚合，输出到独立学习目录，避免覆盖原结果：

```bash
.venv/bin/python scripts/run_tech_benchmark.py \
  --mode evaluate \
  --input outputs/01_techresearch_7b/results.jsonl \
  --summary outputs/learning/summary.json \
  --report outputs/learning/EVALUATION_REPORT.md
```

`evaluate` 使用当前代码和题库重算，不调用生成或 Judge API；若题库或实现有变化，应称为重评，不能冒充原实验快照。缺少输入文件时先读测试夹具，不重新发起收费跑批。

## 5. 理解配置后再运行真实 API

| 文件 | 用途 | 是否完全离线 |
|---|---|---|
| `configs/default.yaml` | 单次真实研究，默认启用多种模块 | 否 |
| `configs/benchmark.yaml` | 有界任务/轮数/输出预算，实验脚本还会覆盖系统开关 | 否 |
| `configs/smoke.yaml` | Mock 工具 + 本地 vLLM 模型 | 否；仍需模型服务 |
| `.env.template` | 连接与环境变量的模板 | 只读模板不发请求 |
| `.env.local` | 真实连接与凭证，必须保密 | 是否发请求取决于运行入口 |

YAML 管行为，环境变量管连接。环境变量加载顺序为 shell 显式值优先，其次 `.env.local`，其次 `.env`；模型 sampling 还有模块级覆盖，详情读 `runner.py`。从项目根目录执行，避免找不到本地 env。

单条研究使用生成模型和检索配置；只有需要外部评测时才需要 Judge 配置。先核对 `.env.template` 中变量名，不把真实 key 粘进代码或学习笔记。

真实运行示例（会调用已配置 API，可能收费）：

```bash
.venv/bin/python scripts/run_single.py \
  --query "解释 vLLM 的 PagedAttention，并区分机制解释与性能证据" \
  --config configs/benchmark.yaml \
  --output_dir outputs/learning_real
```

`preflight_overnight.py` 也会发真实请求，不是免费的离线检查。不要直接启动 120-run 来学习。

## 6. 一周学习安排：每步必须有产物

| 日程 | 内容 | 完成标准 |
|---|---|---|
| 第 1 天 | schemas、单次入口、runner、配置 | 自己画一张调用图，解释输入输出 |
| 第 2 天 | Planner、DAG、状态机、AgentPool | 讲清一次依赖执行与一次超时降级 |
| 第 3 天 | Researcher、Tools、Summarizer | 对照 fake policy 逐步追踪工具循环 |
| 第 4 天 | Source/Claim/Evidence、核验、SQLite | 给出三条证据判定和一个误判案例 |
| 第 5 天 | workspace、审计、压缩、Memory | 每模块写输入/输出/停止条件/实现限制 |
| 第 6 天 | 题库、规则、Judge、统计、跑批 | 手算一个覆盖率与一个配对差值，解释实验混杂 |
| 第 7 天 | 四报告对照、失败分析、面试 | 5 分钟演示一题，回答为什么 agent 可能不如 direct |

可练习但尚未要求你修改的题：为 JSON 解析补非法样例；改变同一个 mock 任务的依赖；做“不相关但含相同数字”的核验反例；同一个 Source 写入 Memory 两次。不要边学边修改真实题库/历史报告来“提高分数”。

## 7. 面试前你必须能独立回答的十个问题

1. 为什么用 DAG，而不是固定顺序调用三个提示词？
2. 题目并发、子任务并发和模型全局并发有什么区别？
3. 单任务超时、replan、IterResearch 各解决什么问题？
4. Claim 如何切分，错误绑定引用会造成什么后果？
5. 来源可访问、来源权威、引用蕴含为什么不同？
6. 内部 verifier、Red Agent、外部 Judge 为什么分开？
7. 压缩省字符是否等于省 token，省 token 是否等于研究更好？
8. Memory 是否真正跨请求复用，怎么避免评测题目泄漏？
9. C→D 同时改变四模块，为什么不能归因给 IterResearch？
10. 什么是已经验证的事实，什么只是预注册目标或待实现能力？

建议回答主线：使用场景 → 数据流 → 两个核心设计 → 评测 → 一个失败例子 → 下一步。原始骨架如为与朋友共同完成，应说明自己的职责，不用背“全都独立自研”的口号。
