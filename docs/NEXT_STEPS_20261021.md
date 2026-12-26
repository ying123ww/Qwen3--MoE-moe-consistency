# Qwen3 MoE 训推一致性：后续工作清单

> 本文件保留为初版候选清单。后续执行顺序、优先级和决策条件请以 [AI Infra 执行计划](AI_INFRA_EXECUTION_PLAN_20261021.md)为准。

整理日期：2026-10-21（Asia/Shanghai）

项目：Qwen3-30B-A3B / 8×A100 / Megatron-LM Training / SGLang Rollout / slime

目标：在明确的训推逐 bit 一致性约束下，找到最新性能瓶颈，验证有效优化，并把收益落到真实 RL Rollout 和完整训练流程。

本文依据用户提供的分析材料整理，并结合仓库 P11–P14 报告修正“已完成”和“待完成”的边界。历史数字来自既有报告，本次仅整理计划，没有重新执行 GPU 实验；原文提及的外部“最新文档”未在本次重新核验。下文未勾选项均为后续任务，建议输出文件名不代表文件已经生成。

## 1. 从哪个基线继续

后续性能对照使用**当前已经通过验收的优化组合**：Full Decode CUDA Graph、QKV/O 小 tile、Residual RMS 融合、Q/K 联合 norm/layout、Router 小 tile。先核对实际运行源码、开关和配置，不能仅凭仓库 HEAD 或包版本确认基线。

| 已有工作 | 仓库记录及适用范围 | 后续处理 |
| --- | --- | --- |
| P11 性能归因 | 已完成原 QKV/O tile、Router 候选未开启时的 Nsight Systems 归因；NCU 因权限未取得硬件计数器 | 工具可复用；结果不能代替 P12 优化后的新 profile |
| P12 小 tile 与融合 | 既定负载下，完整生成延迟三轮配对变化中位数为 −19.93%；160 个候选/参考批对共 163,840 个 target logprob 逐 bit 一致 | 作为后续参考方案；不是任意 batch 或在线 RL 的性能保证 |
| P13 在线 Graph 生命周期 | 权重版本 v0/v1/v2 各 1024 个 target logprob 一致，覆盖两轮真实非零更新后的同步、旧图回放、sleep/wake 和地址失效负例 | 保留回归，扩展新配置时重验；尚不证明标准有状态 Adam 或长期学习效果 |
| P14 容量和边界 | cap16/cap8 在限定拓扑和发送上界下通过多 batch、idle、零接收等有限门禁 | 无需从头证明同一范围；后续补正式性能对照和新增边界 |
| P14 容量收益 | cap8 相比 cap16 的 Torch allocated 峰值仅少约 0.01 MiB；无正式生成延迟收益结论 | 不能把缩容本身写成已完成的性能优化 |

证据入口：

- [工作总览，第 17 节](../slime/alignment_a_preparation/WORK_SUMMARY_20261012.md)
- [P11 完整 Graph 归因](../slime/alignment_a_preparation/P11_FULL_GRAPH_PROFILE_20261012.md)
- [P12 小 tile 与融合](../slime/alignment_a_preparation/P12_FULL_GRAPH_TILES_FUSIONS_20261012.md)
- [P13 真实更新生命周期](../slime/alignment_a_preparation/P13_ONLINE_FULL_GRAPH_LIFECYCLE_20261012.md)
- [P14 容量与边界](../slime/alignment_a_preparation/P14_CAPACITY_MEMORY_BOUNDARIES_20261012.md)

## 2. 执行顺序与优先级

| 编号 | 优先级 | 工作 | 启动条件 | 主要交付物 |
| --- | --- | --- | --- | --- |
| N0 | P0，立即开始 | 冻结基线，重做最新 Performance Breakdown | 无 | 基线清单、性能拆解、下一步决策 |
| N1 | P1，条件推进 | 数值约束下的 Small-M GEMM 选型 | N0 证明 GEMM 仍是值得优化的关键路径 | 合格候选表、shape 分派规则、完整 Graph 收益 |
| N2 | P1，条件推进 | Graph-safe MoE 通信与有效长度优化 | N0 证明 dispatch/combine、padding 或专家路径有显著成本 | 分阶段证据、容量/动态长度方案、跨 rank 门禁 |
| N3 | P2，条件推进 | Dynamic Batching 与 Graph Bucket | 已有真实动态负载，且 padding/调度成本明显 | bucket 对照、吞吐/尾延迟/显存权衡 |
| N4 | P1，必须交付 | RL 端到端吞吐评估 | N0 先采基线，候选通过门禁后完成对照 | rollout 与完整 RL 效率报告 |
| N5 | 独立研究线 | 严格一致性的收益与成本 | 固定轨迹和 logprob 语义已明确 | loss/gradient 对照；必要时再扩展学习实验 |

执行关系：**N0 → 选择 N1/N2/N3 中证据最强的一条 → 三层门禁 → N4**。N4 的基线记录可在 N0 时开始，N5 单独立项。

不预设下一阶段一定继续做 GEMM。若最新瓶颈已经转移，应按测量结果调整主线。

## 3. N0：最新基线与性能拆解

### 3.1 冻结可复现基线

- [ ] 记录项目 commit、未提交改动、实际 worker import 路径及关键源码/扩展 SHA。
- [ ] 记录模型与权重版本、输入数据哈希、dtype、训练和推理各自的 TP/DP/CP/EP、GPU 型号和拓扑。
- [ ] 记录 CUDA、驱动、PyTorch、Triton、SGLang、Megatron、DeepEP、NCCL 的实际版本及运行来源。
- [ ] 固定候选开关、通信配置、接收容量、Graph buckets、并发上限、采样配置、route/logprob 返回方式。
- [ ] 明确 prefill、decode、sampling、生成接口、权重同步和 RL iteration 的计时边界。
- [ ] 区分冷启动/编译/capture 成本与稳态性能；固定预热、cache flush 和缓存复用协议。
- [ ] 重验基线的现有数值门禁及候选真实进入 Graph 的证据，记录具体覆盖范围。

### 3.2 建立工作负载矩阵

- [ ] 先复现已有固定负载：8 个 prompt、1218 个输入 token、每请求 128 个输出、1024 个输出/批；保留同样的返回开销和采样设置。
- [ ] 从真实 rollout 采集活跃请求数、每 rank 实际 token 数、GEMM 的 M/N/K、请求长度和路由分布。
- [ ] 在支持的范围内覆盖小 batch、混合长短序列、请求动态完成、重复 prompt、idle rank 和路由偏斜。
- [ ] 区分提交请求总数、同时活跃请求数、Graph bucket 和算子的实际 M；不能把 batch=12 的排队实验写成 M=12。
- [ ] M=1/2/4/8/16 与 batch=32/64 仅作为候选测试点；扩大并发前先证明容量和图配置支持。

### 3.3 重新采集优化后时间线

- [ ] 复用 Graph 节点到 rank/layer/module 的来源关联，保留原始 trace、解析产物和无法归因的事件。
- [ ] 拆分 Router、QKV、O、Attention、Norm/RoPE、Expert GEMM、DeepEP dispatch/combine、permute/metadata、sampling 和图外调度。
- [ ] 对重点 GEMM 记录实际 M/N/K、dtype、stride/layout、tile、CTA 数、调用次数和延迟。
- [ ] 对 MoE 记录各 rank 的唯一接收 token 数、expert assignments、预留容量、有效行数和实际处理行数；明确计数单位。
- [ ] 同时记录 kernel duration sum、GPU 活动区间并集、Graph replay 延迟及请求 wall time；按跨 stream/rank 依赖识别关键路径，无法判定处明确标记。
- [ ] 检查最慢 rank、等待/同步和重叠关系，不能用平均 rank 或 kernel 时长累加代替端到端结果。
- [ ] 将 profiler 采集和正式性能测量分开；NCU 不可用时，将带宽/occupancy 记为未测，使用受控对照检验假设。

### 3.4 对竞争性假设作出决策

| 假设 | 需要的证据 | 可能推翻或削弱假设的结果 |
| --- | --- | --- |
| H1：Small-M 并行度不足 | 控制输入和实现差异，调整输出 tile，比较 CTA 与延迟 | CTA 增加，但完整路径没有稳定收益 |
| H2：权重访存主导 | 结合实际形状、缓存条件、算术强度估算及可用计数器验证 | 缓存/形状对照不支持访存解释，或固定开销占主导 |
| H3：固定开销主导 | 比较 eager、图内 kernel、完整 replay 与图外调度 | 固定开销很小，主要耗时来自长 kernel 或通信依赖 |
| H4：MoE/容量成本主导 | 分解真实有效行与处理行、dispatch/combine、专家计算和 rank 等待 | 预留容量虽大，但额外计算/读写和关键路径影响很小 |
| H5：bucket/padding/调度主导 | 真实 batch 分布、bucket 映射及 padding 对照 | 修改 bucket 对完整 workload 的收益低于波动 |

**验收：**给出 Top 3 瓶颈、证据范围、可优化部分的收益上界、下一条路线及暂缓其他路线的理由。不能仅用“CTA 少于 SM 数”认定瓶颈。

**交付物：**`baseline_manifest.json`、`workload_manifest.json`、`performance_breakdown.csv`、`latest_profile.md`、`next_experiment_decision.md`。原始数据和 trace 保存在独立 run 目录。

## 4. N1：Alignment-Aware Small-M GEMM

启动条件：N0 确认目标 GEMM 对最新完整路径仍有足够影响。

- [ ] 建立真实 shape 清单，保存多个层、rank、bucket 的激活及权重快照，避免只用随机输入。
- [ ] 优先测试 N 方向细分 tile、warp/pipeline 参数和有限 shape 专用实现，先单变量后组合。
- [ ] 将 GEMV、epilogue fusion 和 Split-K 作为单独候选，逐项检查归约顺序、舍入位置和图兼容性。
- [ ] 对已知失败的 P12 Split-K 保留失败证据；没有新的数值等价设计时不重复投入同一方案。
- [ ] 不把“BK 未变”当作逐 bit 一致的证明；每个配置实际跑门禁。
- [ ] 建立离线候选表，先淘汰数值/显存/Graph 不合格项，再比较速度。
- [ ] 分派键覆盖实际影响行为的 shape、dtype、stride/layout、硬件与实现版本；未覆盖配置回到已验证路径。
- [ ] 在 capture 前确定配置并预热，验证图里实际调用的是所选候选；版本变化后重新验收缓存配置。
- [ ] 验证同一 token 在不同 batch、前缀和 bucket 下的数值表现。

**优化目标：**在 `bitwise_match = true`、显存预算内、Graph 可捕获和回放的约束下，降低完整 decode/生成时间。单 kernel 提速仅作为候选筛选证据。

**验收：**通过第 7 节三层门禁；在预先声明的代表性负载上有可重复收益，其他支持负载没有超出预设预算的回退。不存在稳定收益时记录否定结果并停止该路线。

**交付物：**`gemm_candidates.csv`、已验证配置/分派表、失败候选说明、完整 Graph 和生成性能对照。

## 5. N2：Graph-safe MoE Dispatch 与容量优化

启动条件：N0 证明 MoE 通信、专家计算、无效处理或 rank 等待影响关键路径。

- [ ] 按实际实现梳理 router → dispatch → permute/metadata → expert → combine 的依赖、stream 和通信顺序。
- [ ] 确认固定容量仅预留内存，还是实际引入额外读写/专家计算；不要从 tensor 容量直接推断成本。
- [ ] 在 P14 已验证边界内，对 cap16/cap8 进行无 profiler、交错顺序、独立启动的正式计时；保持缓存和编译协议一致。
- [ ] 根据测量决定是否探索多档容量 Graph、固定地址下的 device-side 有效长度或关键路径重排。
- [ ] 多档容量选择只使用通信前已知的安全上界或经所有参与 rank 协调的信息；不得依赖尚未得到的实际接收数作不安全选择。
- [ ] 定义所有参与 rank 一致的 graph/容量选择、collective 顺序与超界协议，覆盖集中路由、全零接收、idle sender 和最大允许发送行数。
- [ ] 现有 P14 超界行为是通信前拒绝；若新增 fallback，明确切换时点、全 rank 行为及返回正常路径条件，再验证无挂起和无越界。
- [ ] 检查 token permutation、expert combine、加权归约的数值顺序与图中地址生命周期。
- [ ] 记录多图的 capture 时间、Graph pool、缓冲区、显存峰值及 fallback 频率，分别报告冷启动和稳态。

DeepEP Low-Latency 仅作为备选调研项；实现前核实实际安装版本、A100 支持、拓扑与数值契约，不能假定可直接替换 Normal。

**验收：**完整模型与受控路由门禁均通过；通信路径无死锁/越界；对完整 rollout 有稳定收益。若缩容只减少少量内存且没有延迟改善，则保留简单方案。

**交付物：**`moe_stage_breakdown.csv`、容量/有效长度设计、边界门禁结果、正式性能对照及回退协议。

## 6. N3：Dynamic Batching 与 CUDA Graph Bucket

启动条件：已有真实动态工作负载，且 N0 证明 padding 或调度成本值得优化。

- [ ] 采集活跃 batch、请求完成、输入/输出长度、bucket 命中率和实际 padding 分布。
- [ ] 对照当前 bucket、固定指数式 bucket、常见 batch 加密 bucket，以及按实测分布选择的 bucket。
- [ ] 固定到达/提交协议、并发上限和请求集合；说明吞吐与尾延迟的取舍。
- [ ] 检查新增 bucket 对容量上界、KV/Graph pool、capture 时间和显存的影响。
- [ ] 验证同一 token 在不同 batch、bucket、请求组合和完成顺序下的 Router top-k、hidden state 和 logprob。
- [ ] 比较生成吞吐、请求 P50/P95、replay 延迟、padding、峰值显存和初始化成本；样本不足时不作稳定尾延迟结论。

**验收：**在明确显存和延迟预算下提升真实动态负载吞吐，且通过 batch invariance 与生命周期门禁。

**交付物：**真实负载分布、bucket 配置对照、数值覆盖矩阵及吞吐/显存/延迟结果。

## 7. 所有性能候选共用的三层门禁

| 门禁 | 必测内容 | 通过标准 |
| --- | --- | --- |
| Gate 1：Kernel | 实际输入、shape、dtype、stride/layout、多个层/rank；微基准 | 在声明支持范围内 bit pattern 一致；记录不匹配数、非有限值及延迟分布 |
| Gate 2：完整 Decode Graph | 重新 capture、真实候选覆盖、replay、不同 bucket、显存、地址及 fallback | 图内实际执行候选；与参考数值一致；无未解释的 eager fallback 或地址失效 |
| Gate 3：Megatron ↔ SGLang | 中间状态、Router top-k、最终 logprob、动态 batch、真实更新/同步、sleep/wake | 在同一语义和权重版本下满足逐 bit 契约；保存逐项覆盖和所有失败 |

- [ ] BF16/FP16/FP32 输出按对应原始位模式比较，不能用 `allclose` 代替逐 bit 门禁。
- [ ] 区分“候选推理 vs 参考推理”和“推理 vs 训练”；前者通过不能自动证明后者通过。
- [ ] 沿用 P12 的 163,840 个 target logprob 参考回归协议，并单列其仅为候选/参考推理对照的证据范围；新增场景单独统计。
- [ ] 保留 P13 的真实非零更新、旧图读新值、全量同步和地址失效负例；新配置不能直接沿用旧配置结论。
- [ ] 明确温度、top-k/top-p、logprob 返回阶段与归一化语义；greedy 的模型 logprob 不等同于行为分布的 logprob。
- [ ] 所有候选记录 supported / unsupported / failed，不能把跳过的场景记作通过。

## 8. N4：真实 RL 端到端效率

这是性能路线必须完成的交付。N0 时先测当前优化基线，最终再测通过门禁的候选。

- [ ] 固定硬件分配、模型/初始权重、prompt 集、长度协议、奖励和训练配置，记录自然生成导致的 token/route 差异。
- [ ] 同时保留固定轨迹的受控性能对照与真实在线运行，分别说明因果范围和代表性。
- [ ] 拆分 rollout、reward/advantage、training、weight sync、offload/onload 和空闲等待。
- [ ] 对异步/重叠流程使用实际 wall time 与时间线分析，不把阶段耗时简单相加。
- [ ] 记录 rollout tokens/s/GPU、完成请求数、有效训练 tokens/s、训练侧等待 rollout、同步停顿及 GPU 忙闲情况。
- [ ] 明确 GPU 分母：固定 rollout GPU 数，或变动资源下的 GPU-seconds；完整 RL 效率另按总分配 GPU 统计。
- [ ] 有效训练 token 数剔除 padding，明确是唯一样本 token 还是包含重复训练 epoch 的处理量。
- [ ] 确认训练实际有非零梯度和权重变化；诊断奖励/StatelessAdam 实验不能描述为任务收敛证明。
- [ ] 若 rollout 变快但完整 RL 未改善，说明新瓶颈、重叠关系和资源闲置，不强行宣称端到端加速。

对没有重叠的串行阶段，可用 `S = 1 / ((1 - f) + f / s)` 估算收益，其中 `f` 是基线阶段耗时占比、`s` 是该阶段加速比。它只作选题参考，最终结论以实测为准。

**验收：**分别给出 kernel、Graph、生成接口、rollout 和完整 RL 的结果与计时边界；用独立重复说明收益和波动，明确未覆盖的训练配置。

**交付物：**`rl_e2e_benchmark.md`、阶段时间线、原始统计、资源分配和复跑命令。

## 9. N5：一致性价值与成本的独立研究

先做低成本固定轨迹对照，再决定是否投入长程训练。

| 对照组 | 主要问题 |
| --- | --- |
| Baseline | 原始路由/logprob 差异及 loss/gradient 表现 |
| Baseline + R3 | 路由重放能消除哪些差异，还剩哪些数值差异 |
| Full Alignment | 严格对齐如何影响 loss、ratio、梯度及实现成本 |
| Full Alignment + Performance Optimization | 保持同一数值契约时，能恢复多少系统性能 |

- [ ] 核实项目中 R3 的实际含义、实现入口和作用范围，再冻结对照配置。
- [ ] 明确行为策略 `q`、更新前冻结策略 `p0`、当前策略 `pθ` 及各自 logprob 的来源。
- [ ] 固定轨迹、权重版本、advantage 和 loss 配置，比较 logprob、ratio、loss、梯度差异及实际启用的 clipping 行为。
- [ ] 显式覆盖温度语义；例如 T=0.6 的采样分布与原始 softmax 分布不能混作同一比较对象。
- [ ] 先记录短程信号和成本，再决定是否开展真实任务、多随机种子、相同计算预算的长期学习实验。

**验收：**明确严格一致性在哪些条件下有价值、代价是什么、哪些学习效果仍未证明；不从逐 bit 一致直接推导 RL 收敛更好。

## 10. 测量、归档与停止规则

- [ ] 每个实验先写假设、唯一主变量、固定项、工作负载、验收指标和会推翻假设的结果。
- [ ] pilot 用于筛选；胜出候选建议沿用至少三次独立 Engine 配对、交错执行顺序的确认协议。
- [ ] 可从每次 3 批预热、20 批正式测量起步，依据稳态情况调整；轮内样本不冒充独立启动。
- [ ] 报告每轮中位数、配对变化、波动范围、失败次数和回退场景；声明汇总方法及分母。
- [ ] 在实验前确定最低有意义收益、可接受回退、显存和尾延迟预算；不预设必须得到某个加速百分比。
- [ ] 单算子改善若低于整体波动或理论端到端收益过小，则停止继续微调。
- [ ] 每个 run 使用独立 ID，保存命令、环境、源码 SHA、原始统计、正确性结果及失败证据；不覆盖旧产物。
- [ ] 完成报告和可复跑工具纳入版本控制，原始 trace、数据、权重、运行 PID 和节点状态按仓库约定留在本地。
- [ ] 汇总采用“问题 → 证据 → 假设 → 方案/取舍 → 数值门禁 → 端到端收益 → 局限”的结构，便于技术评审和面试讲述。

GPU 执行遵守项目 本地集群约定 的作业核对、自有进程识别和正式任务优先约束。本轮用户已明确取消保号，空闲及任务结束时不恢复保号；交接记录实时日志、GPU 和作业状态，不停止无关作业。

## 11. 第一轮可直接执行的待办

1. [ ] 核对 P12/P13/P14 已发布实现和实际 worker 加载来源，冻结当前优化基线。
2. [ ] 复跑同口径固定负载，取得无 profiler 的性能和数值基线。
3. [ ] 对该版本重新采集 Full Decode Graph 和图外活动，生成逐模块/逐 rank 拆解。
4. [ ] 补充真实动态 batch、路由和接收容量分布，核实实际 M 与 padding 成本。
5. [ ] 评估 Top 3 热点的关键路径影响、收益上界和数值风险，选择一个最小实验。
6. [ ] 同期采集 RL 阶段耗时，确定优化能影响多少实际训练时间。
7. [ ] 按三层门禁推进胜出候选，最后交付完整 RL 效率对照与失败/局限记录。

第一轮完成标志：能用最新测量回答“现在最慢在哪里、下一步改什么、为什么值得改、如何证明没破坏一致性”。

## 第二轮执行状态（2026-10-23）

E06 idle 确认和 E07 CPU scratch pool 均已完成两对独立 GPU 对照与最终审计，整轮配对降幅中位分别为9.1026%和4.7312%，两阶段不合并百分比。完整支持域、原始证据、显式启用方法和实时资源交接见[第二轮报告](INFRA_OPTIMIZATION_ROUND2_20261022.md)。上文未勾选的跨负载、EOS/长尾、有状态 optimizer 和学习效果路线仍为未来工作，不因这两项通过而自动完成。
