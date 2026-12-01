# 技术与工程问题排查记录

更新：2026-11-10。本文件只记录真实核查和实施。不是线上事故记录，也不把模拟问答写成已发生事实。

当前证据入口见 [EVIDENCE_MAP.md](EVIDENCE_MAP.md)：DRB-II 120份报告的7,956条rubric已判齐，10对压缩已完整自动评测。最终指标表 [results.md](../../results.md) 仍标注为待验证目标，不能用目标值替换实测。

| 问题 | 观察与原因 | 当前处理状态 | 验证与剩余边界 |
|---|---|---|---|
| 全栈历史内容分低于直接回答 | 旧30题实验full为3.19、direct为6.01；逐题能看到来源相关性和引用绑定问题 | 已确认历史负结果；没有证明单一根因 | 新实验按模块归因，不能将全部差异归于一个bug或Judge偏差 |
| 先搜索再浏览，同URL正文丢失 | `normalize_sources`此前保留第一次记录，短摘要挡住后续正文 | 已修：有效browser正文优先，保留标题和稳定来源身份、更新hash | `test_browser_body_replaces_search_snippet_and_keeps_identity`；不代表所有网页都能抓到正文 |
| 抓取错误可能成为引用证据 | browser把错误/空页面警告返回为字符串 | 已修：显式工具error和Browser Error/Warning不入证据目录 | `test_failed_observations_are_not_evidence` |
| 两个任务都写S1，最终目录可能指错URL | 任务内编号独立，全局排序重新编号时旧文本未同步 | 已修：按URL/hash生成局部→全局映射，改写输出与Claim，缺来源明确标记 | `test_local_citation_ids_are_remapped_after_catalog_ranking` |
| 表格核心事实没进入核验分母 | 旧提取器跳过所有Markdown表格行 | 已修：以行主体与列名生成事实，保留各单元格及来源列引用 | `test_table_facts_preserve_column_labels_and_cell_citations`；复杂合并单元格/PDF表格仍不支持 |
| 压缩后模型输入没有减少 | 原文先加入prompt，又追加压缩摘要 | 已修：先统一引用再压缩，压缩分支只发送压缩上下文；保存实际输入快照 | `test_compressed_prompt_replaces_raw_worker_outputs`；实际节省幅度还需要真实API对照 |
| Summarizer同步请求阻塞事件循环 | async方法中直接调用同步policy | 已修：合成请求在线程中执行，finally恢复tools | `test_synthesis_runs_off_event_loop_and_saves_mapped_snapshot`与异常恢复测试；取消await不意味着停止底层线程/远端计费 |
| 题目缺参考标签却得到recall满分 | 无required_claims/topic标签返回1 | 已修：缺标签返回None；固定权重规则总分缺必要标签时不计算 | `test_missing_labels_are_unscored_instead_of_full_credit`；旧summary保留原协议，不覆盖 |
| 空Claim分母被解释成0或1 | 空集合与无证据事实混为一谈 | 已修规则指标：空分母N/A，存在无引用事实时coverage=0、unknown计unsupported | `test_empty_claim_denominator_is_unscored_but_uncited_claim_is_unsupported`；独立评审也必须遵循对应协议 |
| 失败运行消耗漏计 | 旧汇总只加成功记录usage | 已修汇总：所有尝试已知usage计入，缺失数量显式报告 | `test_failure_usage_is_counted_separately_from_successful_quality`；未返回的远端usage不能推断为0 |
| Judge缺失时混用规则分进行配对 | 原比较自动回退到不同评分器 | 已修：Judge配对只使用两边有效Judge结果；规则分另列 | `test_judge_missing_never_falls_back_to_rules_for_paired_judge_score` |
| 120条记录被自动称为正式30×4 | 仅按记录数判断，没有验证题目×系统集合 | 已修：核对完整case×system集合，重复记录不能满足条件 | `test_120_repeated_records_do_not_count_as_complete_30x4`；集合完整不代表协议严谨或质量合格 |
| 独立模块对照入口没有配对输出 | without_*已存在，COMPARISONS未涵盖 | 已修：增加对应配对汇总 | `test_existing_without_variants_receive_paired_comparisons`；只表示可运行，不表示已完成全模块消融 |
| worker共享solver/tools可变状态 | run内policy和工具实例复用 | 风险已识别，未在本轮宣称整体隔离已解决 | 需要并发tools/notes串扰回归；现有finally恢复不等于整个run无竞态 |
| 规则否定与语义条件核验薄弱 | 词项重合可把相似但矛盾的句子判支持 | 未声称完全修复 | 主质量判断用独立评审和人工原文核查，未来做语义核验专项 |

相关测试集中在 [test_evidence_revision.py](../../tests/test_evidence_revision.py) 与 [test_benchmark_summary_revision.py](../../tests/test_benchmark_summary_revision.py)。本轮这些修复的测试没有调用网络模型API。

人工复核记录应另附所检查的run_id、query_id、变体、原文位置和分歧，不能用Agent自查代替“人工已复核”。
