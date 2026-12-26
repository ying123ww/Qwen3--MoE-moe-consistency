# E00/E01 实验契约与负载定义

日期：2026-10-21；执行节点：ai_hgx_05，单节点 8×A100-SXM4-80GB。

这是 [执行计划](AI_INFRA_EXECUTION_PLAN_20261021.md)的第一轮配置冻结。具体进程、资源与运行状态保存在对应本地产物中；本文件不代替实际验收结果。

## 参考配置 C

- 模型 Qwen3-30B-A3B，48 层、BF16，模型/训练 checkpoint 与原 P13 相同。
- 训练 TP1/PP1/CP1、EP4、expert TP1；全局训练 GPU 数 8。实际 rank group 由运行记录核验，各维度不能直接相乘。
- 推理 TP8、attention DP2/CP2、EP4、MoE DP2、dense TP1。
- Triton attention/MoE、DeepEP Normal 固定 20SM 通信配置、固定接收容量 16、decode full buckets `[2,4]`，prefill eager。
- 使用 P12 胜出组合：QKV/O 小 tile、Residual RMS、联合 Q/K、Router 小 tile。
- colocate、全量权重同步；保持现有实际 tensor 路径，由训练侧收集后通过 Gloo/IPC 向推理 worker 投递，不能仅凭 CLI 的 nccl 名称判定最终链路。
- CPU offload、precision-aware optimizer、StatelessAdam、每步 reset states、lr=1e-6。当前实验不修改训练数学。
- 原 checkpoint 串行读取与 router readiness 保护保留。host cgroup 900 GiB 为任务内存停止阈值。

## 数值契约

比较同一权重版本、相同完整 token 序列、位置及 mask 的 target logprob；以 FP32 的 int32 位视图比较，禁止用 allclose 代替。

当前采样温度为 0.6。SGLang 的确定性采样路径在温度处理后使用 log_softmax 返回 logprob，训练侧同样进行温度处理；本轮验证这一已实现语义。默认未开启 `SGLANG_RETURN_ORIGINAL_LOGPROB`。其实际运行值及 top-p/top-k 以落盘配置为准。

证据源码：[SGLang sampler](../experiments/sglang-main-sm80/python/sglang/srt/layers/sampler.py)、[训练 loss](../slime/slime/backends/megatron_utils/loss.py)。完整分布一致性不由有限 target-token 门禁自动证明。

自然 rollout 沿用项目的组内独立采样 seed；E01 显式固定 rollout seed=1234，因此每个两样本组使用 1234/1235。它们是可重放的不同随机流，不能把组内响应变为相同样本来获取一致性。

## 本轮负载与比较范围

| 名称 | 配置 | 说明 |
| --- | --- | --- |
| E00 真实更新门禁 | 原 P13 的 4 prompt×2 response、每响应 128 token、ignore_eos、诊断 0/1 reward、3 个权重版本 | 验证迁移节点后的真实更新与 Graph 生命周期；包含侵入性负例，禁止当性能基线 |
| W0 历史独立推理回归 | 原冻结的 8 prompt/1218 输入 token、8×128 输出 | 用于衔接 P12 性能；不同于每轮从数据集抽样的在线门禁 |
| W1-EOS 代理基线 | 现有 DAPO prompt 数据集、每轮 4 prompt×2 response、max response128/context512、自然 EOS、随机奖励 | 保持已有本地训练配置，只撤除 ignore_eos；不是长响应数学任务学习评估 |
| W2 边界负载 | 复用 P14 已验收边界；新增并发或拓扑再扩展 | 12 请求排队不等于 12 个同时活跃请求 |

本地上游示例使用更大 group/batch、更长响应和任务奖励，但该配置不在当前 full-graph/capacity 数值证据范围内。先完成现有配置的 E00/E01；扩展时明确做新门禁，不把短负载结果外推到长程训练。

## E01 计时边界

主参考为 C 的完整同步 RL iteration：从 rollout 发起，到训练、全量同步和 KV onload 阻塞返回。沿用 `RLIterationTimer` 的各阶段，阶段和必须等于整轮时间。

- 正式基线无 profiler，无 P13 的强制 recapture/地址替换负例，无 debug rollout/train tensor dump。
- 每次独立启动 7 轮，前 2 轮作预热；5 轮正式结果先用于辨认主要成本，不冒充 5 次独立启动。
- 低开销训练标记只记录 host wall interval，不额外 CUDA synchronize；嵌套区间不重复相加，也不冒称纯 GPU kernel 时间。
- 固定 8 张已分配 GPU，GPU-seconds=8×正式整轮 wall time，包含等待/切换。
- 记录每轮实际输出、response 长度、奖励、请求完成时间和 seed。采样输出不同要在结果中显示。
- 另跑的 profile 一律单列，不进入正式吞吐统计。

## 正确性与结果的独立验收

E00：要求三个版本真实 rollout/train target logprob 比较通过、全 rank 两轮非零更新、旧图/重捕获一致、storage 替换拒绝和恢复均有证据；原始 P13 独立验收器另行复核。

E01：要求完整轮数与 workload 一一对应、阶段时间正确分割整轮、8 rank optimizer 身份齐全、源码 SHA 未变化、运行退出成功。完成 E01 只产生当前基线，不产生优化加速百分比。

在 E01 结果之前，不决定实施 GEMM、多容量 Graph 或更大并发。先以当前主成本和最慢 rank 的证据选择 E02/E03。

用户已于本次明确取消保号；本轮及任务结束后均不启动保号任务。只清理本任务拥有的进程树，保留外部 Slurm 分配和无关任务。
