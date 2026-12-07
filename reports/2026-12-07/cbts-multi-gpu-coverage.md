# CBTS Multi-GPU Coverage Selection Report

统计时间：2026-11-30 13:37 至 2026-12-07 15:43（北京时间）

数据来源：CI OpenSearch `cbts_info`、Jenkins 构建的 CBTS selection artifact，以及各构建提交版本的 test-db 和 stage 定义。

## 结论

- 在 `cbts_info` 中能确认需要 multi-GPU 且 approval label gate 已打开的 52 次 pre-merge 决策里，13 次命中 coverage，候选命中率为 **25.0%（13/52）**。
- 这 13 次 coverage 决策全部为 shadow 模式，实际应用次数为 **0**。
- 对这 13 次 shadow selection 与对应构建基准逐项对比，单节点 multi-GPU 的加权 shadow skip rate 为 **43.2%（2,883 / 6,667 条 YAML 测试条目）**；保留 3,784 条。13 次中 10 次产生条目裁剪。
- 若每个 PR 只取这 13 次中时间最晚的一次，6 个 PR 的加权 shadow skip rate 为 **44.4%（1,338 / 3,016）**。

单节点 multi-GPU coverage selection 于 2026-11-30 05:37 UTC 合入主分支，见 [PR #22934](https://github.com/NVIDIA/TensorRT-LLM/pull/22934)。合入时间不意味着每个 PR 构建立即使用了该版本。

## Coverage 命中情况

| 口径 | 构建次数 | 不同 PR 数 |
|---|---:|---:|
| Pre-merge 决策中，multi-GPU required 且 approval label gate open | 52 | 23 |
| 其中 `scope=coverage` | 13 | 6 |
| 其中 coverage 实际应用 | 0 | 0 |

25.0% 的分母是上述 52 次具有明确调度标记的 pre-merge 决策，以构建次数计数，同一 PR 的重跑会重复计入。它不是所有应运行多卡 CI 的总体命中率：fallback 记录没有可靠提供这两个调度标记，不能据此确定其多卡调度资格。

查询时间窗内 `cbts_info` 返回 1,448 条记录，查询没有超时，也没有 shard 失败。记录覆盖多种 CBTS 状态，不应全部作为上述 52 次的分母。

## 单节点 multi-GPU Shadow Skip Rate

| PR | Jenkins 构建 | 每次基准条目 | 每次保留条目 | 每次 shadow skip rate |
|---|---|---:|---:|---:|
| 21403 | 73210 | 531 | 531 | 0% |
| 22951 | 73245、73358 | 531 | 531 | 0% |
| 21403 | 73266、73322、73371 | 552 | 168 | 69.6% |
| 23019 | 73579、73703、73740 | 491 | 237 | 51.7% |
| 22882 | 74070、74112 | 503 | 234 | 53.5% |
| 22720 | 74213 | 499 | 285 | 42.9% |
| 22512 | 74300 | 440 | 223 | 49.3% |
| **总计（13 次构建）** | | **6,667** | **3,784** | **43.2%** |

三次 0% 的决策保留了完整 multi-GPU 测试。总计以所有构建的跳过条目之和除以基准条目之和，并非对各构建百分比取简单平均。每个 PR 取最后一次的口径选用构建 73371、73358、73740、74112、74213 和 74300。

## 方法和限制

1. 从 OpenSearch 选择 `pre_merge`、`scope=coverage`、`b_non_cbts_multi_gpu_required=true` 且 `b_multi_gpu_label_gate_open=true` 的 13 条记录，并确认 `b_cbts_applied=false`。
2. 下载每次构建记录中的 shadow selection artifact，核对 artifact 决策与 OpenSearch 记录；以该构建提交版本的 `L0_Test.groovy` 和 test-db 作为基准。
3. 根据 stage 条件匹配 YAML 测试条目，按 stage family 汇总，同一 family 的多个 pytest-split shard 只计一次。对于决策中强制保留的 multi-GPU stage，按完整基准计入保留数。
4. 统计范围为默认 pre-merge 的单节点 multi-GPU stage；排除多节点、post-merge 和 on-demand stage。

`cbts_info` 的 `d_case_skip_rate`、`l_cbts_cases` 和 `l_total_cases` 是整个调度测试集合的综合指标，并未单独拆出 multi-GPU。13 次 coverage shadow 决策的综合加权 skip rate 为 35.5%，不能用作多卡 skip rate。

这里的 skip rate 统计 YAML 测试条目，而非展开后的 pytest case 数；也不是实测 GPU 时间或资源节省。由于这 13 次均为 shadow 决策，不能将其当作已实际跳过的测试。

构建详情可通过 [Jenkins L0_MergeRequest_PR](https://prod.blsm.nvidia.com/sw-tensorrt-top-1/job/LLM/job/main/job/L0_MergeRequest_PR/) 和上表中的构建号查看。
