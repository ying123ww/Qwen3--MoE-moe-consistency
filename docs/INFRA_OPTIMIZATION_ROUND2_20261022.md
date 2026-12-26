# 第二轮：rollout 收尾与 CPU 临时缓冲

> 本分支保留实验方法、指标和代码。文内的运行编号及产物文件名用于追溯原实验，原始数据、日志和检查点未随代码发布。

日期：2026-10-22；结果更新：2026-10-23，Asia/Shanghai。E06/E07 实验节点 ai_hgx_03、历史 allocation `1046062`，8×A10080GB、64CPU、1TiB，CPU affinity `0-31,64-95`。该 allocation 已于实验结束后取消，当前资源见交接段。继续取消保号，仅清理自有进程。

**E06 idle 策略的配对整轮中位耗时下降中位数为 9.1026%；E07 在两侧固定 adaptive idle 后，scratch CPU 临时缓冲的新增下降为 4.7312%。** 两个实验分别通过全部门禁及最终独立审计，达到预先声明的工程门槛，百分比不相加或相乘。候选仍由单次运行显式启用，原生产默认未改。

## 已有基线与机会

E05 候选整轮中位 34.606458s，训练 RPC 占正式总时长 66.43%，optimizer host max-rank 中位 10.619365s，rollout/reward/data 中位 5.893232s。五个正式 iteration 均在完成生成后触发 abort 并等待 3s 重试；8.7% 是当时 `3/34.6` 的机会量级。E06 采用同节点的新 C/O、O/C 对照，未把 E05 历史绝对耗时当作本次加速分母。

## E06：idle 确认策略与预先协议

固定 E03/E05 已接受的 `inplace-mul` CPU optimizer，选型源码 SHA 保持不变。使用 E05 原 64 输入及 seed4321/4322、`enable_thinking=false`、4 prompt×2 response、natural EOS/max response128/context512、诊断 0/1 奖励与 StatelessAdam/reset states。该数据已使用过，本次属于工程筛选确认。

顺序 C/O、O/C，每次全新启动：3 轮数值门禁＋2 轮无转储预热＋5 轮正式计时。

- C：`reference` 保留 abort→load 查询→3s 重试、一次有效零确认的正常节奏。
- O：`adaptive` 先取服务器时钟基线，再发送 abort；以 50/100/200/400/500ms 退避查询，完整 DP0/1、每 DP 快照不早于基线、连续两次零才返回。允许复用同一份新 idle 快照，因为 idle scheduler 可以睡眠；只按 3s cadence 重发 abort，180s deadline 包含 HTTP。
- 两侧共同安全修正：异常、未知/缺失 load 结构、无效计数及不完整 DP 覆盖明确失败；abort HTTP `max_retries=1`，由本层控制重试。旧失败路径的行为改变单列，正常路径未给 reference 新增固定等待。
- 保留上层 pending 任务清理、同步前 idle 及权重/KV 版本契约。

冻结协议（`protocol.json`）预先要求：全部数值、实际 optimizer 来源、全 10 轮轨迹/奖励/长度/请求 seed 和 status、源码与运行环境验收通过；每次 server 调用成功且最终 requests=0；reference 正式 idle 中位至少 2.9s，adaptive 至多 0.5s；两对整轮均改善，配对下降中位数至少 2%。这是工程采用阈值。

## E06：正式结果与资源分母

序列状态（`state.json`）为 `complete`、`accepted=true`。配对比较（`comparison.json`）与独立最终审计（`independent-final-audit.json`）结论一致；独立审计从原始记录重建，未调用实验比较器。

| 独立启动对照 | C 整轮中位 s | O 整轮中位 s | 整轮中位下降 | C idle 中位 s | O idle 中位 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 第 1 对，C/O | 34.430094 | 31.632246 | 8.1262% | 3.026226 | 0.165427 |
| 第 2 对，O/C | 34.786752 | 31.280555 | 10.0791% | 3.025171 | 0.164297 |

两对均改善，配对下降中位数 **9.1026% ≥ 2%**，idle 目标全部满足。两个 reference 的每个正式 iteration 均实际 sleep 3s；adaptive 的十个正式 iteration 中九次 sleep 0.15s、一次 0.05s，最终均确认 idle。所有正式样本保留。

| Run | 5 轮正式 wall 合计 s | 正式 GPU-seconds，8×wall | 正式输出 token / response | cgroup 观测峰值 GiB |
| --- | ---: | ---: | ---: | ---: |
| p1-ref | 172.776670 | 1382.213358 | 5120 / 40 | 884.634 |
| p1-opt | 158.035808 | 1264.286463 | 5120 / 40 | 884.664 |
| p2-opt | 156.326734 | 1250.613874 | 5120 / 40 | 885.438 |
| p2-ref | 173.227555 | 1385.820442 | 5120 / 40 | 876.527 |

两个 C 正式区间合计 **346.004225s / 2768.033800 GPU-seconds**，两个 O 合计 **314.362542s / 2514.900337 GPU-seconds**，对应合计减少 **31.641683s / 253.133462 GPU-seconds**。四个 run 的正式区间共 660.366767s、5282.934137 GPU-seconds、20,480 token、160 条 response；这些分母不含初始化、数值门禁、预热及清理。合计时长的比例与配对中位数比例各自计算；20 个正式 iteration 是四次启动内的重复测量。

| Run | Rollout/reward/data 中位 s | Training RPC 中位 s | 全量权重同步中位 s | Optimizer host 中位 s |
| --- | ---: | ---: | ---: | ---: |
| p1-ref | 5.892515 | 23.333489 | 4.214062 | 10.682720 |
| p1-opt | 3.060991 | 22.870139 | 4.796187 | 10.586489 |
| p2-opt | 3.020545 | 22.871580 | 4.256461 | 10.471553 |
| p2-ref | 5.905102 | 22.836992 | 4.749926 | 10.693551 |

Optimizer 列为每轮最大 rank host interval 再取五轮中位，包含等待与提交。不同区间中位数不可相加。按正式阶段耗时求和，两对 rollout/reward/data 合计减少 **28.792470s**，idle 调用合计减少 **28.692935s**；整轮合计减少 31.641683s 的其余部分包含训练、同步与生命周期波动，不能全部归给 idle 或 CPU kernel。本次两侧 optimizer 实现相同。

## 数值、来源与生命周期证据

- 四个 run 各有 16 条真实更新记录，前两次更新覆盖 8 rank 全部 FP32 CPU masters；每 run 比较 61,064,245,248 个元素、独立重算 1,617,152 个样本元素，均为 0 bit mismatch。v0/v1/v2 每版本各 1024 个 target logprob exact；四个 run 合计 12,288 个 target logprob。
- 四次启动的全部 10 轮/80 请求，完整 token、FP32 rollout logprob、奖励、prompt、响应长度、逻辑索引、请求 seed 与 status 均一致。该比较覆盖预热与门禁轮；逐位 teacher logprob 门禁覆盖前三版本。
- 每 run **225 个冻结源码路径**完全相同；独立审计核对全部 **900 份归档及审计时当前来源 SHA**。实际每侧均为 12,634 个 InplaceStatelessAdam 子 optimizer，选型 SHA `27aee477f9bebc1e35eb667d59867cbc47428b510804bef1ba7fb1fb7c1dc264`；wrapper、实际运行栈、输入和 GPU 身份一致。大型完整 checkpoint bytes 未重新哈希。
- 所有 40 次 server idle 调用均成功、最终 requests=0；adaptive 实际 DP size=2、pre-abort query=1、末两次计数为零，最终两个 DP 快照均不早于有限服务器时间基线。倒数第二次逐 poll 时间戳未序列化，其新鲜度由冻结且已测试的运行时条件保证。
- 每 run 每 rank 正式区间 **640 次 native full replay**、纯全局 decode eager 为 0。计数为五轮正式区间 aggregate；prefill、全局 prefill 期间局部 decode eager 及 idle 事件另列，不能据此宣称每轮回放数或全程无 eager。

每 run 原始 `iterations.jsonl`、`metrics/workload.jsonl`、`metrics/idle-poll.jsonl`、`candidate-gates.json`、`baseline-analysis.json`、`host-span-breakdown.csv`、NVML 遥测及独立子审计均保留。示例：第一对候选原始 idle（`idle-poll.jsonl`）、第二对候选结果（`results.json`）。

## 启动修复、范围与交接

仅 p1-opt 在任何 RL iteration 之前，遇到 router `discover_metadata` 明确失败；确认 metadata HTTP200、worker 列表为空后重发原 `POST /workers` 一次，随后正常就绪。记录于注册重试（`bootstrap-registration-retries.jsonl`）。辅助 monitor 的来源与 PID 记录（`router-repair-monitor.json`）、源码归档（`infra-e06-router-repair.py`）及 .a-tmp/infra-e06-router-repair.log（`infra-e06-router-repair.log`）保留；归档 SHA 与登记一致。启动修复未进入正式计时，也未改变模型数学、源码或实验配置。

每个 run 消费 64 个输入中的 40 个 prompt、80 个 response；所有响应均为 **128 token、TRUNCATED**。natural EOS 已启用，仍未观测到提前 EOS。结果覆盖相同 allocation 内的两个启动配对、短输出、诊断合成奖励、StatelessAdam/reset states；真正 EOS 拖尾、长输出、真实奖励、有状态 Adam、学习效果与统计显著性仍未验证。E03/E05 历史百分比不与本次百分比相乘。

截至 E06 结束：四个 `handover.json` 均确认自有 GPU 进程释放、未恢复保号；执行端又单独远端检查 GPU 为空，监督 PID57310 与 router monitor PID65496 已退出，allocation `1046062` 保留。这是 E06 结束时的历史检查，记录中的 PID 不代表当前存活进程。后续 CPU pilot 与 E07 GPU 正式结果分别记录如下。

## 复现 E06

需要在已授权且 GPU 空闲的 ai_hgx_03 allocation 中使用以下命令；新 run 使用新 series 名，已完成目录不可覆盖。按整个序列冻结 Python 文件集和字节，每个 run 结束后验证 GPU 释放，外部 NVML 每 10s 采样；正式 GPU 窗口不并行运行 CPU pilot。

```bash
cd "$(git rev-parse --show-toplevel)"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
python -u \
slime/alignment_a_preparation/gpu_tools/infra_execution/run_idle_pairs.py \
--series infra-e06-idle-hgx03-YYYYMMDD-NN --expected-host ai_hgx_03
```

单次 `run_baseline.py` 可显式使用 `--idle-policy adaptive`；该入口默认仍为 `reference`。`run_idle_pairs.py` 自动安排两侧策略。整轮协议、数据 SHA、环境和复现版本以已归档 manifest 为准；完整日志：series 日志（`infra-e06-idle-hgx03-20261022-01.log`）。E06 前已完成 **363 项 CPU 回归**；E07 安装后新增 **80 项 CPU 检查通过**，日志见安装后回归（`infra-e07-installed-tests-20261023.log`）。CPU 回归不能替代实际性能与数值验收。

## E07：CPU pilot 准入通过

候选 `optimizer_scratch.py` 使用每进程最多 2GiB 的 flat CPU FP32 pool，`torch.abs(out=...)` 覆盖完整视图，再保持 `mul_/add_/addcdiv_` 顺序；非连续、超限、别名或并发占用回退已接受的临时分配路径。实际 GPU 准入要求全 rank pool 确实使用、reuse 逐轮增长、容量等于最大 master，且零 fallback。

CPU pilot 结果（`result.json`）与独立审计（`independent-final-audit.json`）均通过。八个 worker 各 4 线程，读取已接受 E06 p1-ref 的真实 shape/stride/数量及全部 12,634 个同质 optimizer 配置；操作数为合成固定参数和梯度，内存为 pageable。实际训练的 pinned 内存、NUMA 放置、传输及其他 RL 阶段没有在 CPU pilot 中复现。

| CPU 交错轮 | 参考 max-rank 步骤中位 s | scratch 中位 s | 配对下降 |
| --- | ---: | ---: | ---: |
| 1 | 8.621655 | 7.780790 | 9.7529% |
| 2 | 8.842328 | 7.782327 | 11.9878% |
| 3 | 8.845900 | 7.780100 | 12.0485% |

每段 2 次预热、5 次正式更新；先对齐步骤取八 rank 最大耗时，再取正式五步中位。三轮配对降幅中位 **11.9878% ≥ 5%**。全部 336 行、168 组 C/O 完整状态 SHA 一致；265,314 次 scratch lease 覆盖所有参数，零 fallback，所有池容量不超过 2GiB 并与实际最大张量一致。四份CPU 来源归档（`archive-map.json`）逐份 SHA 核对通过。

CPU 运行 1076.665s，自有 RSS 观测峰值 236.258GiB、cgroup 峰值 238.670GiB。远端清理证据（`cleanup.json`）按 start_ticks 核对父进程、八 worker 和 resource tracker 全部退出；GPU 空闲，cgroup 回落至约 3.884GiB。CPU 结果仅允许进入 GPU 实验，不代表端到端收益。

## E07：四次 GPU 独立启动完成

冻结协议（`protocol.json`）沿用预声明条件：两侧固定已接受的 `adaptive` idle，仅 optimizer `inplace-mul/scratch` 不同；3 轮数值门禁、2 轮无转储预热、5 轮正式，同一 E05 输入、seed4321/4322 和 template。独立启动顺序 C/O、O/C；全部数值、来源、10 轮轨迹、Graph、fresh DP idle 与全 rank pool 门禁通过、两对均改善且配对下降中位至少 2% 才采用。CPU pilot 与正式 GPU 窗口未并行。

序列状态（`state.json`）为 `complete`、`accepted=true`；配对比较（`comparison.json`）的全部门禁为 true。最终独立审计（`independent-final-audit.json`）为 `passed=true`、`accepted=true`，从原始记录重建，未调用实验比较器。

| 独立启动对照 | C 整轮中位 s | O 整轮中位 s | 整轮中位下降 | C / O idle 中位 s |
| --- | ---: | ---: | ---: | ---: |
| 第 1 对，C/O | 31.283547 | 29.709056 | 5.0330% | 0.165193 / 0.166353 |
| 第 2 对，O/C | 31.321976 | 29.934608 | 4.4294% | 0.164918 / 0.164583 |

配对整轮中位下降的中位数为 **4.7312% ≥ 2%**，两对均改善，四个 adaptive 正式 idle 中位均低于 0.5s。此为同一 allocation 中两个独立启动配对的工程采用结论；五轮 iteration 是每次启动内的重复测量。CPU pilot 的 **11.9878%** 仅为合成操作数下的 CPU 准入结果，不能报告成 GPU 整轮收益；E06 的 **9.1026%** 与 E07 的 **4.7312%** 分别报告，不相加或相乘。

| Run，链接为原始结果 | 5 轮正式 wall 合计 s | 正式 GPU-seconds，8×wall | 正式 token / response | cgroup 观测峰值 GiB |
| --- | ---: | ---: | ---: | ---: |
| p1-ref（`results.json`） | 156.940128 | 1255.521021 | 5120 / 40 | 885.970 |
| p1-opt（`results.json`） | 149.056048 | 1192.448386 | 5120 / 40 | 885.162 |
| p2-opt（`results.json`） | 150.714283 | 1205.714267 | 5120 / 40 | 885.745 |
| p2-ref（`results.json`） | 157.142272 | 1257.138173 | 5120 / 40 | 885.617 |

由四份原始 `iterations.jsonl` 的正式轮 5–9 重算：两个 C 合计 **314.082399s / 2512.659194 GPU-seconds**，两个 O 合计 **299.770332s / 2398.162653 GPU-seconds**，合计减少 **14.312068s / 114.496541 GPU-seconds**。四个正式区间总计 **613.852731s / 4910.821847 GPU-seconds**、20,480 token、160 条 response；不含初始化、门禁、预热及清理。GPU-seconds 是八卡分配时间，不能解读为实测 kernel active time。合计资源量的比例与配对中位数比例各自计算。表中 cgroup 峰值含 cache，是历史启动/运行观测，不能视为 optimizer 独占内存或当前现场用量。

| Run，链接为原始 host CSV | Rollout/reward/data 中位 s | Training RPC 中位 s | 全量同步中位 s | Optimizer host 中位 s |
| --- | ---: | ---: | ---: | ---: |
| p1-ref（`host-span-breakdown.csv`） | 3.029281 | 22.732679 | 4.529482 | 10.554106 |
| p1-opt（`host-span-breakdown.csv`） | 3.025938 | 21.386100 | 4.373569 | 8.954435 |
| p2-opt（`host-span-breakdown.csv`） | 3.028000 | 21.500161 | 4.678586 | 8.906958 |
| p2-ref（`host-span-breakdown.csv`） | 3.057049 | 22.839451 | 4.690920 | 10.438017 |

phase 由 timer 重算并与各 run 的 `baseline-analysis.json` 核对；每份 host CSV 含 8 rank×5 轮×6 阶段共 240 条记录，optimizer 列先逐轮取最大 rank host interval，再取五轮中位。该区间含提交与等待，不是纯 CPU kernel 时间。按正式阶段求和，Training RPC 共减少 **12.287893s**，rollout/reward/data 减少 **0.826175s**，同步减少 **0.178867s**，其余生命周期和计时开销合计减少 **1.019132s**。四个 run 均已采用 adaptive，两侧正式 idle 调用总差仅约 **0.103419s 增加**，不能把 E07 归为再次移除 3s 等待。不同阶段或 rank 的中位数不可相加。

## E07：数值、真实池使用与来源

- 每 run 前两次真实更新有 16 条 rank 记录，比较全部 **61,064,245,248** 个 FP32 CPU master 元素、0 bit mismatch；每 run 独立重算 **1,617,152** 个保存的真实输入样本元素。v0/v1/v2 各 **1024** 个 target logprob exact。四次共 64 条更新记录、244,256,980,992 个更新元素比较、6,468,608 个样本元素重算、12,288 个 target logprob；计数限定该门禁窗口。
- 每次启动全部 **10 轮 / 80 请求**的完整 token、FP32 rollout logprob、奖励、prompt、长度、逻辑索引、请求 seed 和 status 一致，覆盖门禁、预热及正式轮。每 run 消费原 64 输入中的 40 个 prompt、80 条 response；所有 response 均为 **128 token、TRUNCATED**。
- 每次 C 实际运行 **12,634 个 InplaceStatelessAdam**，每次 O 实际运行 **12,634 个 ScratchStatelessAdam**；外层均为 8 Chained、16 Distributed、16 HybridDeviceOptimizer。CPU masters 总量 **113.741020GiB**，全部观测为 pinned。选型 scratch SHA 为 `94e027aae2756d96a60c730f4c90534d6444df659599698b42cfe6901fe1a9c0`，参考沿用 E03 的 `27aee477f9bebc1e35eb667d59867cbc47428b510804bef1ba7fb1fb7c1dc264`。
- 两个 O 的八 rank 各有全部 10 轮池记录，共 **160 份快照**，reuse 每轮增加、零 fallback，容量始终等于各 rank 最大实际 master 且低于 2GiB/rank。rank0/7 各 **770,546,688 bytes**，rank1/6 各 **474,113,024 bytes**，rank2–5 各 **41,943,040 bytes**，每个候选启动合计保留 **2,657,091,584 bytes = 2.474609375GiB**。每次累计 16 次 allocation、126,324 次 reuse，即 126,340 次 lease；正式窗口无新增池 allocation。2GiB 是每进程保留池上限，不是总 optimizer 或 RSS 上限。独立池审计：p1-opt（`independent-pool-audit.json`）、p2-opt（`independent-pool-audit.json`）。
- 四份 manifest 各冻结 **228 个来源路径**，共 **912 份归档**；包含 225 个继承来源及新增 E07 工具，四次来源表完全相同。164 个前置证据输入也已冻结，实际类/源码、运行环境、输入和 GPU 身份门禁通过。整个序列及最终独立审计期间保持源码冻结，独立审计核对 912 份归档与 228 个审计时当前来源 SHA 全部一致，审计完成后解除冻结；完整大型 checkpoint bytes 未重新哈希。
- 40 次 idle 调用全部成功且最终 requests=0，policy 均为 adaptive，实际 DP=2、pre-abort 查询数=1、末两次观测计数为零；每次最终两个 DP 快照均不早于 pre-abort 服务器时钟基线。倒数第二次逐 poll 时间戳未保存，其新鲜度由冻结且已测试的运行时代码保证。20 个正式 idle 中 17 次 sleep 0.15s、3 次 0.05s。
- 每 run 每 rank 正式五轮 aggregate 为 **640 次 native full replay**、纯全局 decode eager 为 **0**；prefill、全局 prefill 期间局部 decode eager 和 idle 事件另列。不能据此宣称每轮回放数或全程无 eager。

独立数值与来源子审计全部通过：p1-ref（`independent-reference-audit.json`）、p1-opt（`independent-candidate-audit.json`）、p2-opt（`independent-candidate-audit.json`）、p2-ref（`independent-reference-audit.json`）。最终独立报告记录四份子审计及两份池审计 SHA，并独立重建资源、phase、host、全轨迹与历史清理结果。

## E07：启动修复、边界与交接

仅 p1-ref 在任何 RL iteration 前发生 router `discover_metadata` 明确失败；确认 metadata HTTP200、worker 列表为空后重发原 `POST /workers` 一次，随后就绪。见注册重试（`bootstrap-registration-retries.jsonl`）、辅助 monitor 来源/PID（`router-repair-monitor.json`）、辅助源码归档（`infra-e07-router-repair.py`）及辅助日志（`infra-e07-router-repair.log`）。修复发生在全部计时轮之前，未改数值或实验配置。

E07 复用已经使用过的 E05 输入，是短输出工程筛选；natural EOS 已启用，实际仍全部截断，未覆盖提前 EOS 拖尾。诊断 0/1 合成奖励、StatelessAdam/reset states 不证明真实奖励学习、长期效果或有状态 Adam；长响应、跨 allocation 泛化与统计显著性未验证。保留池容量与 cgroup 峰值分别报告，不能将二者等同。

E07 于 2026-10-23 02:58 CST 完成，四份 `handover.json` 与序列状态记录自有 GPU 进程释放、`restore_keepalive=false`。执行端在 **11:24–11:26 CST** 重新只读核验，八卡 compute-apps 为空；历史监督 PID47410、router monitor PID54907 及已知 child PID31356/31374/87329 均不存在。详见实时节点交接（`final-resource-handover.json`）及allocation 复核（`allocation-followup.json`）。

历史 allocation `1046062` 在 `sacct` 为 `CANCELLED by 0`，结束于 **05:07:11 CST**，晚于 E07 完成，不影响本次测量；它已不再保留。当前 SSH PAM cgroup 属于同节点 `job_1046499/step_extern`，`squeue` 显示 allocation `1046499` 为 RUNNING。此次仅只读检查，未对任何作业执行提交、停止或取消；没有本轮正式任务或保号任务运行，继续遵守用户取消保号的要求。上述现场时间与历史实验交接明确区分。

## 复现与显式启用 E07

三个 E07 工具安装后的 80 项 CPU 检查通过；正式启动前检查 27 个实验 Python 文件、225 个继承来源及164 个冻结输入。复跑须使用新 series 名，已完成目录不可覆盖；下面以占位名称表示新序列：

```bash
cd "$(git rev-parse --show-toplevel)"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
python -u \
slime/alignment_a_preparation/gpu_tools/infra_execution/run_scratch_pairs.py \
--series infra-e07-scratch-hgx03-YYYYMMDD-NN --expected-host ai_hgx_03 \
--idle-series slime/alignment_a_preparation/gpu_runs/infra-e06-idle-hgx03-20261022-01 \
--cpu-pilot slime/alignment_a_preparation/gpu_runs/infra-e07-cpu-hgx03-20261023-01
```

单次运行通过 `run_baseline.py --idle-policy adaptive --optimizer-variant scratch` 显式启用本轮组合；这是 opt-in 入口，原生产默认未修改，不能称为全局部署。完整日志见序列日志（`infra-e07-scratch-hgx03-20261023-01.log`）；各 run 原始 `iterations.jsonl`、`metrics/workload.jsonl`、`metrics/idle-poll.jsonl`、`metrics/scratch-rank-*.jsonl`、`candidate-gates.json`、`baseline-analysis.json`、host CSV、NVML、manifest 与源码归档均保留，复现版本以归档字节及协议为准。
