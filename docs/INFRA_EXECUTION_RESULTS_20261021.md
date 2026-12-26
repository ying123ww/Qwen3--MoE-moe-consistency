# AI Infra 执行结果：E00 / E01 / E03 / E05 / E06 / E07

> 本分支保留实验方法、指标和代码。文内的运行编号及产物文件名用于追溯原实验，原始数据、日志和检查点未随代码发布。

实验日期：2026-10-21 起；状态更新：2026-10-23，Asia/Shanghai。E00/E01/E03 执行节点 ai_hgx_05，单节点 8×A100-SXM4-80GB；后续 E05/E06/E07 在 ai_hgx_03 分别独立对照。

实验定义见 [契约](INFRA_EXPERIMENT_CONTRACT_20261021.md)，推进顺序见 [主计划](AI_INFRA_EXECUTION_PLAN_20261021.md)。本文只记录本轮实际完成的证据；尚未取得的新性能数据不沿用历史百分比。

## E00：新节点真实更新与生命周期门禁通过

运行目录：infra-e00-online-hgx05-20261021-01（`infra-e00-online-hgx05-20261021-01`）。独立验收器通过，不仅依据启动器退出状态。

| 验收项 | 本轮结果 |
| --- | --- |
| 初始权重 v0 | 1024 个 target logprob，0 bit mismatch |
| 第一次真实更新后 v1 | 1024 个 target logprob，0 bit mismatch |
| 第二次真实更新后 v2 | 1024 个 target logprob，0 bit mismatch |
| 8 rank 真实更新 | 前两轮梯度非零、抽样 FP32 CPU master 参数实际变化；全 rank 验收通过 |
| 旧图读取新权重 | v1/v2 输出相对上一版本发生变化；旧图与同权重重新捕获的输出一致 |
| Graph 生命周期 | 每 rank 10 次捕获，覆盖两个 bucket；完整参数/KV 地址、图对象与 pool 身份检查通过 |
| sleep/wake、全量同步 | 所需恢复及完整同步 bucket 经独立事件重建验收 |
| 存储替换负例 | 每 rank 旧图被拒绝，重建后恢复一致 |
| GPU P2P | 8 卡之间的读/写矩阵均通过 |
| Host cgroup 观测峰值 | 885.597 GiB；停止阈值 900 GiB；不等于 GPU 显存峰值 |
| 清理 | E00 自有 GPU 进程释放，未恢复保号 |

峰值对应的 cgroup 统计约含 RSS 367.605 GiB、cache 517.987 GiB。不能把总峰值直接视为 optimizer 状态内存，也不能未经进一步核实就把全部 cache 当作可立即回收空间。

软件记录：Python 3.12.13、PyTorch 2.11.0+cu129、Triton 3.6.0、Ray 2.47.1、Transformer Engine 2.16.1、DeepEP 1.1.0+6845ffd、NCCL 2.28.9、驱动 550.90.07。SGLang 包 metadata 为 0.0.0，实际来源由运行路径及关键源码 SHA 标识。

数据集为本地 DAPO JSONL，10,490,834 bytes，SHA256：`cc9c39c2aa19177abe9464741e121cf4cac90fd25484ef3cdf86535101e3a5b6`。模型 config/index 和训练 checkpoint metadata 记录哈希；加载期间没有重新哈希全部大型权重文件。

关键证据：

- 逐版本 target logprob 门禁（`target-logprob-bit-gate.json`）
- 独立生命周期验收（`independent-online-lifecycle-validation.json`）
- 环境、关键源码与输入审计（`environment-and-source-audit.json`）
- 实际作业日志（`job.log`）

范围：既定模型/拓扑、3 个版本、两轮更新后的有限回归，使用 StatelessAdam/reset states 与诊断奖励。包含重捕获和地址替换探针，不能用于报告稳态性能、长期学习或标准有状态 Adam 结论。

## E01：正式基线

E00 独立验收及资源释放后，完成自然 EOS、random reward 的短输出代理负载，2 轮预热 + 5 轮正式计时，退出、源码、数据和全 rank 回放验收通过。

正式重跑目录：infra-e01-eos-hgx05-20261021-02（`infra-e01-eos-hgx05-20261021-02`）。这是当前 C 的新基线，不是新增优化加速结论。

| 整轮阶段 | 5 轮阶段中位数 s | 占正式总时间比例，按阶段耗时求和 |
| --- | ---: | ---: |
| Training RPC，含内部搬运 | 24.258 | 68.52% |
| Rollout / reward / 数据返回 | 5.717 | 16.41% |
| 权重同步 | 4.204 | 12.38% |
| Rollout offload | 0.537 | 1.59% |
| Rollout weights onload | 0.208 | 0.84% |
| Rollout KV onload | 0.085 | 0.25% |

整轮中位数 **35.441665 s**。5 轮正式 wall time 共 **177.055429 s**，对应正式区间 **1416.443431 GPU-seconds**；不含初始化、E00 或预热成本。正式输出 5120 token、40 条 response，全部达到 128 token 上限；这组数据尚未覆盖实际 EOS 拖尾。不同阶段中位数不可相加冒充整轮中位数。

训练细分的“每轮最慢 rank host interval 再取中位数”：optimizer_step **12.030 s**、forward_backward **2.453 s**、wake_up **3.128 s**、sleep **2.997 s**、actor CPU backup **1.897 s**。这些是 host 区间，可能包含阻塞/异步提交，跨 rank 最大值不可再相加当作 GPU 关键路径。

每 rank FP32 CPU masters 约 **14.218 GiB**，8 rank 合计 **113.741 GiB**，观测到的全部 master tensor 已 pinned。实际链包括 ChainedOptimizer、DistributedOptimizer、HybridDeviceOptimizer 和 StatelessAdam。该事实支持不再重复投入已部署的 pinning 修复。

每 rank 正式区间 **640 次 native full replay**，纯全局 decode eager 回退 **0**。rank4–7 各有一次全局 prefill 期间的局部 decode eager，单独分类，不能宣称整个请求全程只有 Graph。峰值 cgroup 观测 **885.565 GiB**。结束后自有 GPU 进程已释放。

证据：结果（`results.json`）、独立汇总（`baseline-analysis.json`）、host 分段 CSV（`host-span-breakdown.csv`）、GPU 遥测（`gpu-telemetry.jsonl`）。当前只有一次独立启动，5 个正式 iteration 不等于 5 次独立实验。

第一次运行 `infra-e01-eos-hgx05-20261021-01` 在首轮训练的身份采集处失败：测量代码读取了多子 optimizer 的 `ChainedOptimizer.optimizer` 便利属性，触发其断言。没有正式 iteration 样本，不进入性能统计。修复为遍历实际 `chained_optimizers`，并新增对应 CPU 回归；失败日志、源码快照及资源释放记录保留，没有修改训练数学或重新解释失败为数值结论。

资源约束：实际 CPU cpuset 为 `0-31,64-95`，全部位于 NUMA 0；允许内存节点为 `0-1`。GPU 0–3 靠近 NUMA 0，GPU 4–7 靠近 NUMA 1。保留分配内的行为，不越过 cpuset；后续使用全 rank 时间解释差异，不能仅由拓扑断言它已是瓶颈。

## 基于 E01 的选题决策

| 机会 | 当前证据 | 本轮处置 |
| --- | --- | --- |
| CPU optimizer / 搬运 | 训练 RPC 占整轮 68.52%；optimizer host 区间约 12.03 s，8 rank 均有明显成本 | 优先验证 CPU 临时分配；保持线程、NUMA、搬运顺序不变，先隔离一个变量 |
| sleep/wake 与 actor CPU backup | host 区间约 3.00 / 3.13 / 1.90 s；区间含依赖与等待 | 留作后续机会；不能把这些中位数相加当作可兑现的 GPU 收益 |
| 全量权重同步 | 占正式总时长约 12.38%；已识别实际 NCCL 收集与 Gloo/IPC 投递链路 | 候选之一，暂不叠加异步同步或旧权重 rollout 语义 |
| 继续细调 rollout GEMM / 并发 | rollout/reward/数据返回合计约 16.41%；该短负载全部到 128 上限 | 本轮不扩大搜索；长输出与真实 EOS 尾部尚未测量，不能据此否定其他负载的 rollout 优化价值 |

已实际加载 pinning/event 修复，全部 FP32 CPU masters pinned；不把重做已有修复作为新增贡献。该决策只适用于本轮短代理负载。

## E03：CPU optimizer 临时分配（三对验收通过）

选择 D1 的一个小改动：把 StatelessAdam 新分配的 `abs` 输出直接用于后续 `mul_`，保持逐元素运算顺序，减少一份临时输出及确定性模式下的初始化写入。共享 reference 源码保持原样，候选通过单独的 opt-in 类接入，限定 CPU FP32 masters。

CPU pilot 已完成：72 MiB FP32 参数、固定梯度、每参数一个子 optimizer，3 个交错轮次，单进程。4 threads 时，三个轮内中位数的中位数从 **10.538 ms → 8.602 ms（−18.37%）**；输出哈希、16 组数值分支/特殊位模式检查通过，CUDA 未初始化。它不包含 D2H/H2D，不能视为完整 optimizer 或 RL 收益。

预先冻结的三对协议（`protocol.json`）：顺序 C/O、O/C、C/O，每次独立启动，3 轮门禁 + 2 轮无转储预热 + 5 轮正式计时。采用条件是全部数值门禁通过、每对全部请求轨迹一致、三对均改善、配对中位整轮时间下降至少 2%。本对照使用固定 128 输出、诊断 0/1 奖励、seed1234/1235，与 E01 自然 EOS/random reward 分开解释。

| 独立对照 | C 正式中位 s | O 正式中位 s | 整轮时间下降 | 10 轮/80 请求轨迹 |
| --- | ---: | ---: | ---: | --- |
| 第 1 对，C/O | 35.145725 | 34.217988 | 2.64% | 全部相同 |
| 第 2 对，O/C | 35.673026 | 33.985854 | 4.73% | 全部相同 |
| 第 3 对，C/O | 35.473299 | 34.461662 | 2.85% | 全部相同 |

三对配对整轮时间下降的中位数为 **2.8518%**，全部配对均改善，满足预先设定的 2% 工程采用门槛。序列状态（`state.json`）为 `complete`、`accepted=true`；独立配对汇总（`comparison.json`）保留未舍入数据。六次独立启动均位于 ai_hgx_05 的同一 allocation；三对是独立启动重复，不能把每次五个正式 iteration 当作五次独立实验，也不据此声称统计显著性或跨节点泛化。

optimizer 的“每轮最大 rank host interval 再取中位数”：第一对 **11.923 → 10.628 s**，第二对 **11.984 → 10.566 s**，第三对 **11.895 → 10.795 s**。这是 host 区间，不是纯 CPU kernel 或纯 GPU 时间。

六个 run 的 `baseline-analysis.json` 已由 CPU 分析器复核，并补齐各自的 `host-span-breakdown.csv`；每份 CSV 含 8 rank × 5 个正式 iteration 的 240 条阶段记录，原 JSON 内容未变。示例：第三对参考 CSV（`host-span-breakdown.csv`）、第三对候选 CSV（`host-span-breakdown.csv`）。

六个运行均已独立验收：每次启动的前两次实际更新覆盖全部 8 rank FP32 CPU masters，16 条更新记录累计 **61,064,245,248** 个元素比较，0 bit mismatch；另有 **1,617,152** 个真实输入片段元素从保存的原始数据独立重算；v0/v1/v2 各 1024 target logprob 逐 bit 一致。每次正式区间产生 5120 token、40 条 response；每 rank 640 次 native full replay，纯全局 decode eager 回退为 0。每对全部 10 轮、80 条请求的 token、FP32 logprob、奖励和逻辑索引轨迹一致。

实际类与源码审计覆盖全部六次启动：每次 C 有 **12,634 个原 StatelessAdam** 子 optimizer，O 有 **12,634 个 InplaceStatelessAdam**；外层每次均有 8 个 Chained、16 个 Distributed 和 16 个 HybridDeviceOptimizer。已冻结源码表在六次启动中完全一致，表内实际加载类的源码 SHA 全部吻合，没有只依据请求开关认定候选生效。Megatron 的 `optimizer.py` 与 `distrib_optimizer.py` 当时未进入冻结/归档列表；运行时身份记录中的两份 SHA 在全部六次启动中一致，这只能证明已记录时点的一致，不能补称为完整的运行前后冻结审计。

原始 `metrics/workload.jsonl` 的 `reward_kind=random` 沿用了 `args.rm_type` 标签；实际使用 manifest 中的 `diagnostic`、启动参数 `reward_hooks.alternating_reward` 和记录的 0/1 奖励。该 metadata 误标不改变训练输入；原始记录保留，不能把本实验描述为 random reward 对照。

第一对候选第 6 轮的 **31.710 s** 低值主要还包含 rollout 从参考该轮 **5.837 → 2.928 s** 的变化，不能全归因于 CPU 优化。所有样本保留，使用五轮中位数和三对独立结果，不取最快一轮。

第一组参考在初始化时发生 router 异步 metadata 查询超时；确认服务 metadata 正常且 worker 列表为空后，重发原注册请求恢复。证据记录在该 run 的 `bootstrap-intervention.json`，操作发生于全部迭代计时之前。启动注册重试另由各 run 的 `bootstrap-registration-retries.jsonl` 记录；没有因此更改源码或数值配置。

六次运行的 `handover.json` 均记录自有 GPU 进程已释放；未恢复保号。总日志（`infra-e03-pairs-hgx05-20261021-01.log`）与各 run 的原始状态保留历史 PID，不代表当前存活进程。只读 NUMA 观察器在后四次运行的初始门禁阶段保存进程总量快照，没有调整亲和性或内存策略，也不能把进程总量直接视为 optimizer 张量的放置位置。

## E05：hgx03 预留输入确认通过

预先冻结协议（`protocol.json`）及 最终对照（`comparison.json`）：`complete`、`accepted=true`。两侧在 ai_hgx_03 的同一 allocation `1046062` 分别独立启动；没有直接与 hgx05 的绝对耗时比较。候选源码 SHA 保持 E03 选定值不变。

| 指标 | C：reference | O：inplace-mul |
| --- | ---: | ---: |
| 正式整轮中位 s | 36.266546 | 34.606458 |
| 5 轮正式 wall time 合计 s | 182.157404 | 172.893408 |
| 对应正式 GPU-seconds | 1457.259235 | 1383.147264 |
| 正式输出 token / response | 5120 / 40 | 5120 / 40 |
| Optimizer：每轮最大 rank host interval 中位 s | 12.588746 | 10.619365 |
| Training RPC 阶段中位 s | 24.931958 | 22.933446 |
| 启动/运行 cgroup 观测峰值 GiB | 885.367 | 885.604 |

正式整轮中位下降 **4.5775%**，满足预先声明的“不回退”条件；两个启动的全部 **10 轮 / 80 个请求** 的完整 token、FP32 rollout logprob、奖励、prompt 和长度均一致。五轮合计资源量由原始 wall time 求和，因此其下降比例与中位数比例分别计算，不能混用。optimizer 的 host 区间包含等待与提交；不同窗口的中位数不可相加，不能将整轮节省全部等同于纯 CPU 计算节省。

两侧实际 optimizer 身份和全部 **212** 个冻结源码及归档 SHA 均一致并符合各自 variant；reference 为原 StatelessAdam，candidate 为 InplaceStatelessAdam，各 12,634 个 CPU 子 optimizer。实际 8 rank 均为 4 Torch threads，确定性和初始化写入开关开启，**113.741 GiB** FP32 CPU masters 全 pinned。每侧两次真实更新累计 **61,064,245,248** 个 FP32 元素比较、0 bit mismatch；另独立重算 **1,617,152** 个样本元素；v0/v1/v2 各 **1024** 个 target logprob exact。每 rank 正式区间 **640** 次 native full replay，纯全局 decode eager 回退 **0**。

保留输入先在 CPU 准备：prepared-input.json（`prepared-input.json`）。重建选型的 40 个 prompt、核对全部 10 轮 token 哈希后排除它们，保留原 DAPO 中 64 个不同 prompt；32 短、32 中。数据 SHA256 `f473efb64c1a07ceac0fc3fa7f62a3073f049180cfc41a84c72862b7b912e15f`；新 seed4321/4322、自然 EOS、`enable_thinking=false`、最大响应 128、上下文 512，诊断 0/1 奖励与 StatelessAdam/reset states。正式测量前 3 轮门禁、2 轮无转储预热。

实际消费 40 个不同 prompt（20 短、20 中），正式区间为 20 个 prompt（8 短、12 中），各生成两条 response；正式 prompt 89–356 token、完整序列 217–484 token，训练输入共 **13,930** token。两侧全部 80 条 response（正式 40 条）均为 128 token 且 `TRUNCATED`。**自然 EOS 配置已启用，但未观测到提前 EOS，不能声称覆盖 EOS 长尾。** 输入不重叠按原始 prompt 内容核对，不证明任务语义或分布完全独立。

参考侧每一正式轮内分别计算，再对五轮取中位：请求 P50/P95 为 **2.816/2.833 s**，两条 response 的 prompt group 完成 P50/P95 为 **2.831/2.835 s**，八请求整批跨度 **2.837 s**。这些请求区间与 driver rollout/reward/data 的 **5.899 s** 不同，不能混为整个 rollout 成本，也不能将 40 请求视为 40 次独立重复。

最终独立审计（`final-independent-audit.json`）重新核对双方数值门禁、424 份归档及当前来源 SHA；额外将 **1,617,152** 个保存的真实更新样本的 before/gradient/after/config 跨 C/O 逐 bit 对比，全部一致。按五轮阶段耗时求和，Training RPC 减少 **10.627 s**，同步增加 **1.702 s**，rollout/reward/data 增加 **0.497 s**，其余生命周期合计减少 **0.836 s**，得到整轮合计减少 **9.264 s**。请求 P95（逐轮计算后再取中位）为 **2.833→2.840 s**，没有测到 rollout 加速；当前收益证据集中在训练路径。

这是一次未参与选型的保留输入确认。它与 E03 的三对结果分别报告，不混合成跨负载统计，也不建立长期学习、有状态 Adam、真实奖励、长输出或统计显著性结论。第一轮交付在声明的短代理负载内完成；候选通过显式 `--optimizer-variant inplace-mul` 启用，默认 reference 保留。

证据：参考结果（`results.json`）、候选结果（`results.json`）、参考独立审计（`independent-holdout-audit.json`）。两侧的 manifest、argv、环境/输入审计、host CSV、NVML 遥测、原始门禁与 source-snapshots 均保留。

## E05 结束时资源交接

最终节点检查（`final-handover.json`）确认 E05 结束时 ai_hgx_03 没有 GPU 计算进程，本轮监督、Ray head 和辅助 monitor 已退出，当时没有本轮正式任务且未启动保号。Slurm allocation `1046062` 当时保留，未取消其他作业。这是历史交接，当前资源见 E07 交接段。根日志 .a-tmp/infra-e05-holdout-hgx03-20261022-01.log（`infra-e05-holdout-hgx03-20261022-01.log`）及各 child 日志可追溯。

## E06：rollout 收尾 idle 策略，两对验收通过

冻结协议（`protocol.json`）、配对结果（`comparison.json`）及独立最终审计（`independent-final-audit.json`）均为 accepted；序列状态（`state.json`）为 `complete`。四次启动位于 ai_hgx_03 的同一 allocation `1046062`，顺序 C/O、O/C；每次 3 轮门禁＋2 轮无转储预热＋5 轮正式。

两侧固定已接受的 InplaceStatelessAdam、E05 原输入与 seed4321/4322。C 保留 3s abort/load 重试节奏；O 采用 50ms 起步的短间隔退避，要求完整 DP0/1、快照不早于 pre-abort 服务器时钟基线且连续两次零才返回。异常与未知 load 结构两侧均明确失败；保留 pending drain、同步前 idle 和权重/KV 契约。完整策略与复现命令见[第二轮报告](INFRA_OPTIMIZATION_ROUND2_20261022.md)。

| 独立对照 | C 整轮中位 s | O 整轮中位 s | 整轮中位下降 | C / O 正式 idle 中位 s |
| --- | ---: | ---: | ---: | ---: |
| 第 1 对，C/O | 34.430094 | 31.632246 | 8.1262% | 3.026226 / 0.165427 |
| 第 2 对，O/C | 34.786752 | 31.280555 | 10.0791% | 3.025171 / 0.164297 |

**配对整轮时间下降中位数为 9.1026%**，两对均改善，超过预先设定的 2% 门槛；两个 C 的正式 idle 中位均 ≥2.9s，两个 O 均 ≤0.5s。两个 reference 的每个正式轮都实际 sleep 3s；候选十个正式轮中九次 sleep 0.15s、一次 0.05s。全部样本保留。两个启动配对是独立重复，五轮正式 iteration 是启动内的重复测量。

| Run | 5 轮正式 wall 合计 s | 正式 GPU-seconds | 正式输出 token / response |
| --- | ---: | ---: | ---: |
| p1-ref | 172.776670 | 1382.213358 | 5120 / 40 |
| p1-opt | 158.035808 | 1264.286463 | 5120 / 40 |
| p2-opt | 156.326734 | 1250.613874 | 5120 / 40 |
| p2-ref | 173.227555 | 1385.820442 | 5120 / 40 |

两个 C 正式 wall/GPU-seconds 合计 **346.004225 / 2768.033800**，两个 O 为 **314.362542 / 2514.900337**，合计减少 **31.641683s / 253.133462 GPU-seconds**。全部四个正式区间共 **660.366767s / 5282.934137 GPU-seconds**；不含初始化、数值门禁、预热及清理。总和的比例与配对中位数比例分别计算。

| 阶段中位，C → O | 第 1 对 s | 第 2 对 s |
| --- | ---: | ---: |
| Rollout/reward/data | 5.892515 → 3.060991 | 5.905102 → 3.020545 |
| Training RPC，含搬运 | 23.333489 → 22.870139 | 22.836992 → 22.871580 |
| 全量权重同步 | 4.214062 → 4.796187 | 4.749926 → 4.256461 |
| Optimizer：每轮最大 rank host interval 的中位 | 10.682720 → 10.586489 | 10.693551 → 10.471553 |

按五轮阶段耗时求和，两对 rollout/reward/data 共减少 **28.792470s**，idle 调用共减少 **28.692935s**；其余训练、同步及生命周期波动均保留。本次 optimizer 代码没有变化，不能把全部整轮差额解释为 CPU 计算收益，也不能相加不同阶段的中位数。

四个 run 全部 **10 轮/80 请求**的 token、FP32 rollout logprob、奖励、prompt、长度、逻辑索引、请求 seed/status 一致，跨四次启动也一致。每 run 前两次真实更新包含 16 条 rank 更新记录、**61,064,245,248** 个 FP32 元素比较及 **1,617,152** 个真实样本元素独立重算，0 bit mismatch；v0/v1/v2 各 **1024** 个 target logprob exact。四次共 64 条更新记录、244,256,980,992 个更新元素比较、6,468,608 个样本元素重算及 12,288 个 target logprob；这些是既定门禁窗口内的计数。

四次实际均为 **12,634 个 InplaceStatelessAdam** 子 optimizer，沿用 E03 选型 SHA；**225 个冻结来源**完全相同，独立最终审计核对 **900 份归档及审计时当前 SHA**，运行栈、输入和 GPU 身份一致。大型完整 checkpoint bytes 未重新哈希。每次全部 server idle 调用均成功且最终 requests=0，实际 policy/DP=2/pre-abort 查询数及最终两个 DP 快照的新鲜度均由原始 telemetry 独立核验；倒数第二次逐 poll 时间戳未保存，其新鲜度由已冻结测试的运行时代码保证。

每 run 每 rank 正式区间 **640 次 native full replay**，纯全局 decode eager **0**。这是五轮 aggregate，未采集每轮 replay；prefill、全局 prefill 期间局部 decode eager 与 idle 事件分别记录，不能解释为全程只有 Graph。

仅 p1-opt 在任何 iteration 前发生 router metadata 注册失败；确认 metadata HTTP200 且 worker 列表为空后，重发原 `POST /workers` 一次恢复。重试记录（`bootstrap-registration-retries.jsonl`）、辅助来源/PID（`router-repair-monitor.json`）及归档源码（`infra-e06-router-repair.py`）保留，归档 SHA 与登记一致；未进入正式计时或改变数值配置。

本次复用 E05 输入，每 run 实际消费 40 个 prompt、80 个 response，所有响应均为 **128 token、TRUNCATED**。natural EOS 已启用，仍没有提前 EOS 证据。诊断 0/1 奖励是合成信号；结果限定短代理负载与 StatelessAdam/reset states。真实奖励学习、长输出、EOS 拖尾、有状态 Adam、跨分配泛化和统计显著性均未建立；历史 E03/E05 百分比不与本次百分比相乘。

E06 四个 `handover.json` 与序列最终状态均记录 GPU 已释放，执行端在其结束后远端确认 GPU 为空；监督 PID57310、router monitor PID65496 已退出，未恢复保号，allocation `1046062` 保留。这是 E06 结束时的历史资源记录。后续 CPU-only pilot 与 E07 GPU 均已完成，分别记录如下；各 run 原始 timer、workload、idle、实际 optimizer 身份、数值门禁、host CSV、NVML 与独立子审计均保留。

## E07：CPU pilot 与正式 GPU scratch 对照完成

候选在每进程最多 2GiB 的 CPU FP32 pool 内复用 denominator 临时缓冲，保持已接受的 `mul_/add_/addcdiv_` 算术顺序。CPU pilot（`result.json`）和独立审计（`independent-final-audit.json`）通过：八 worker×4 线程、E06 真实 master shape/stride/数量及 12,634 个配置，三轮交错 C/O 的 max-rank CPU 步骤中位下降分别为 **9.7529% / 11.9878% / 12.0485%**，配对中位 **11.9878%**。全部 336 行、168 组状态 SHA 一致，265,314 次 lease、零 fallback。操作数为合成数据且内存 pageable，未复现训练 pinned 内存、NUMA 与传输，因此仅用于 GPU 准入。

CPU pilot 共 1076.665s，自有 RSS 峰值 236.258GiB、cgroup 峰值 238.670GiB；清理记录（`cleanup.json`）按 start_ticks 确认父进程、八 worker 和 resource tracker 退出。完整 CPU 数据、四份来源归档及局限见[第二轮报告](INFRA_OPTIMIZATION_ROUND2_20261022.md)。CPU pilot 未与 E07 正式 GPU 窗口并行。

E07 GPU 冻结协议（`protocol.json`）将两侧 idle 固定为已接受的 adaptive，C 为 `inplace-mul`，O 为 `scratch`；ai_hgx_03 allocation `1046062` 内独立启动 C/O、O/C，每次 3 轮数值门禁＋2 轮无转储预热＋5 轮正式。沿用 E05 已使用输入、seed4321/4322、thinking disabled、response128/context512、诊断 0/1 奖励与 StatelessAdam/reset states。全部数值/来源/轨迹/Graph/idle/pool 门禁通过、两对均改善且配对中位下降至少 2% 才采用。

序列状态（`state.json`）为 `complete`、`accepted=true`；配对结果（`comparison.json`）全部门禁为 true。最终独立审计（`independent-final-audit.json`）为 `passed=true`、`accepted=true`，未调用实验比较器，从原始记录重建全部结果。

| 独立对照 | C 整轮中位 s | O 整轮中位 s | 整轮中位下降 | C / O adaptive idle 中位 s |
| --- | ---: | ---: | ---: | ---: |
| 第 1 对，C/O | 31.283547 | 29.709056 | 5.0330% | 0.165193 / 0.166353 |
| 第 2 对，O/C | 31.321976 | 29.934608 | 4.4294% | 0.164918 / 0.164583 |

**配对整轮中位下降的中位数为 4.7312%**，两对均改善，超过预先设定的 2% 工程阈值，四个 idle 目标均满足。CPU pilot 的 11.9878% 不是 GPU 整轮收益；E06 的 9.1026% 与 E07 的 4.7312% 不相加或相乘。两个配对处于同一 allocation；五轮正式 iteration 是启动内的重复测量，不能当作五次独立实验。

| Run，链接为原始结果 | 5 轮正式 wall 合计 s | 正式 GPU-seconds，8×wall | 正式 token / response | cgroup 峰值 GiB |
| --- | ---: | ---: | ---: | ---: |
| p1-ref（`results.json`） | 156.940128 | 1255.521021 | 5120 / 40 | 885.970 |
| p1-opt（`results.json`） | 149.056048 | 1192.448386 | 5120 / 40 | 885.162 |
| p2-opt（`results.json`） | 150.714283 | 1205.714267 | 5120 / 40 | 885.745 |
| p2-ref（`results.json`） | 157.142272 | 1257.138173 | 5120 / 40 | 885.617 |

由四份原始 `iterations.jsonl` 正式轮 5–9 重算：两个 C 合计 **314.082399s / 2512.659194 GPU-seconds**，两个 O 为 **299.770332s / 2398.162653 GPU-seconds**，减少 **14.312068s / 114.496541 GPU-seconds**。四个正式区间总计 **613.852731s / 4910.821847 GPU-seconds**、20,480 token、160 条 response；不含初始化、门禁、预热或清理。GPU-seconds 表示八卡分配时间，合计资源量与配对中位数分别计算。表中 cgroup 峰值含 cache，为历史启动/运行观测，不等于 optimizer 独占内存或当前现场用量。

| 阶段中位，C → O | 第 1 对 s | 第 2 对 s |
| --- | ---: | ---: |
| Rollout/reward/data | 3.029281 → 3.025938 | 3.057049 → 3.028000 |
| Training RPC，含搬运 | 22.732679 → 21.386100 | 22.839451 → 21.500161 |
| 全量权重同步 | 4.529482 → 4.373569 | 4.690920 → 4.678586 |
| Optimizer：每轮最大 rank host interval 的中位 | 10.554106 → 8.954435 | 10.438017 → 8.906958 |

phase 与各 run 的 `baseline-analysis.json` 一致；host CSV 每份有 240 条正式记录，先逐轮取最大 rank 再取中位。按正式阶段求和，Training RPC 减少 **12.287893s**，rollout/reward/data 减少 **0.826175s**，同步减少 **0.178867s**，其余生命周期和计时开销减少 **1.019132s**。正式 idle 总时长反而增加约 **0.103419s**，本次不是再次移除 3s 等待。host interval 含等待与提交，不等同纯 CPU kernel；不同阶段中位数不可相加。原始示例：p1-opt host CSV（`host-span-breakdown.csv`）、p2-opt baseline 分析（`baseline-analysis.json`）。

四个 run 每次前两次真实更新覆盖 8 rank 全部 FP32 CPU masters，共 16 条记录、**61,064,245,248** 个元素比较、0 bit mismatch；每次独立重算 **1,617,152** 个真实样本元素，v0/v1/v2 各 **1024** 个 target logprob exact。四次合计 64 条更新记录、244,256,980,992 个更新元素比较、6,468,608 个样本元素重算及 12,288 个 target logprob。每次全部 **10 轮 / 80 请求**的完整 token、FP32 rollout logprob、奖励、prompt、长度、逻辑索引、请求 seed/status 一致，跨四启动也一致。

每次 C 有 **12,634 个 InplaceStatelessAdam**，每次 O 有 **12,634 个 ScratchStatelessAdam**；外层均为 8 Chained、16 Distributed、16 HybridDeviceOptimizer，**113.741020GiB** CPU masters 全部观测为 pinned。scratch 选定 SHA 为 `94e027aae2756d96a60c730f4c90534d6444df659599698b42cfe6901fe1a9c0`，参考保持原选型 SHA。每 run 冻结 **228 个来源路径**，四次合计 **912 份归档**；来源表相同，继承 225 个来源和 164 个前置输入均冻结。最终独立审计核对 912 份归档与 228 个审计时当前来源 SHA 全部一致，源码在审计完成后解除冻结；完整大型 checkpoint bytes 未重新哈希。

两个 O 的八 rank 各有 10 轮真实 pool 记录，共 **160 份快照**，reuse 逐轮增加且零 fallback；rank0/7、rank1/6、rank2–5 的容量分别为 **770,546,688 / 474,113,024 / 41,943,040 bytes**，均等于该 rank 最大 master 且低于 2GiB/rank。每个候选启动合计保留 **2,657,091,584 bytes = 2.474609375GiB**，16 次 allocation＋126,324 次 reuse＝126,340 次 lease，正式窗口未再 allocation。p1 pool 独立审计（`independent-pool-audit.json`）、p2 pool 独立审计（`independent-pool-audit.json`）均通过。2GiB/rank 是保留池上限，与总 optimizer 内存和 cgroup 峰值分开解释。

全部 40 次 idle 调用成功、最终 requests=0，实际 adaptive/DP=2/pre-abort query=1、末两次观测零计数与最终两 DP 快照不早于服务器基线均成立；倒数第二次逐 poll 时间戳未保存，其新鲜度由冻结测试过的运行时条件保证。20 个正式轮中 17 次 sleep0.15s、3 次0.05s。每 run 每 rank 正式五轮 aggregate **640 次 native full replay**、纯全局 decode eager **0**；prefill、全局 prefill 期间局部 decode eager、idle 另列，未逐轮采集 replay。

仅 p1-ref 在 iteration 前 router `discover_metadata` 失败，metadata HTTP200 且 worker 列表为空后重发原注册一次，随后就绪。见原始重试（`bootstrap-registration-retries.jsonl`）、辅助来源/PID（`router-repair-monitor.json`）与辅助源码归档（`infra-e07-router-repair.py`）；修复未进入计时或改变数值配置。

各次消费原 64 输入中的 40 个 prompt、80 条 response，全部为 **128 token、TRUNCATED**。本次复用已使用的 E05 数据，是诊断合成奖励、StatelessAdam/reset states 下的工程筛选；natural EOS 已启用但未观测提前 EOS。长输出、EOS 拖尾、真实奖励学习、有状态 Adam、跨 allocation 泛化及统计显著性均未建立。

单次 `run_baseline.py --idle-policy adaptive --optimizer-variant scratch` 可显式启用本轮组合；仍为 opt-in，原生产默认未改，未声称全局部署。完整序列日志（`infra-e07-scratch-hgx03-20261023-01.log`）、数值/轨迹/池原始记录、NVML、host CSV 与源码归档保留。四份独立数值/来源子审计均通过：p1-ref（`independent-reference-audit.json`）、p1-opt（`independent-candidate-audit.json`）、p2-opt（`independent-candidate-audit.json`）、p2-ref（`independent-reference-audit.json`）。最终报告记录四份子审计与两份池审计 SHA，并独立复核资源、phase、host 和全轨迹。

E07 于 **2026-10-23 02:58 CST** 完成，四份 `handover.json` 及序列状态记录自有 GPU 进程释放、`restore_keepalive=false`。执行端 **11:24–11:26 CST** 重新只读检查八卡 compute-apps 为空，历史监督 PID47410、router monitor PID54907 及已知 child PID31356/31374/87329 均不存在。证据：实时节点交接（`final-resource-handover.json`）、allocation 复核（`allocation-followup.json`）。

历史 allocation `1046062` 已于 **05:07:11 CST** 结束，`sacct` 显示 `CANCELLED by 0`，晚于实验完成；不能再称其当前保留。当前 SSH PAM cgroup 为同节点 `job_1046499/step_extern`，`squeue` 显示 allocation `1046499` RUNNING。本次检查没有提交、停止或取消任何作业；没有本轮正式任务或保号任务运行，继续保持用户取消保号的要求。E05/E06 资源段均为当时历史交接，与这次现场核对分开解释。

## 可复跑工具与检查

[执行入口说明](../slime/alignment_a_preparation/gpu_tools/infra_execution/README.md)提供 E00/E01/E03/E05 命令、资源与清理约束、计时范围。第一轮新增测量与候选工具 154 项 CPU 检查通过，覆盖阶段核算、GPU 分母、缺失数据拒绝、原行为/异常保持、图审计位于计时区间之外及多子 optimizer 身份采集；它们不替代上述真实 GPU 验收。

本轮只对 P13 启动器增加显式 `--expected-host` 参数与主机记录，默认仍为原节点；数值实现及既有历史结果未被改写。新测量代码另置于 `gpu_tools/infra_execution/`。

新增验证器已按真实 optimizer 身份/归档 SHA 和实际响应长度复验六个 E03，均通过，分别写入 `candidate-gates-revalidated.json`，未覆盖原报告。154 项 CPU 检查包含原 80 项、46 项身份/变长门禁和 28 项保留协议/结果拒绝回归。新运行修正奖励标签并归档 Megatron wrapper 源码；候选实现 SHA 保持选型时不变。

第二轮 E06/E07 结果、完整 CPU pilot 及复现命令见[第二轮报告](INFRA_OPTIMIZATION_ROUND2_20261022.md)。E06 前完成 **363 项 CPU 回归**；E07 工具安装后另有 **80 项 CPU 检查通过**，见安装后回归日志（`infra-e07-installed-tests-20261023.log`）。这些检查与真实 CPU pilot、GPU 数值门禁和最终独立审计分别记录，不替代实际性能证据。
