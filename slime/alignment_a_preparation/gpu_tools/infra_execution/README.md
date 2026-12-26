# AI Infra 执行入口

这组工具执行 `docs/AI_INFRA_EXECUTION_PLAN_20261021.md` 的 E00/E01/E03/E05。使用当前 P12 胜出组合、P13 串行 checkpoint/readiness 保护和既有 RL iteration timer。

## 执行条件

在项目根目录、已分配且空闲的 8 张 GPU 上执行。E00/E01/E03 已在 `ai_hgx_05` 完成；E05 按用户指定迁移到 `ai_hgx_03`，两侧在同一新节点重新启动。`run_baseline.py` / `monitor_gpu.py` 默认 host 仍为 05，迁移时须显式传 `--expected-host ai_hgx_03`。所有 run ID 必须唯一；各入口使用项目 GPU 实验锁、启动前占用检查和 900 GiB 作业内存停止阈值。

本轮用户明确取消保号。入口只清理自己启动的 Ray 进程树，不调用全局 `ray stop` 或 `pkill`，不取消外部 Slurm 分配。

## E00：迁移节点后的真实更新与生命周期门禁

```bash
python \
  slime/alignment_a_preparation/gpu_tools/p13_online/run_online.py \
  --expected-host ai_hgx_05 \
  --run-id infra-e00-UNIQUE_ID \
  --timing-run slime/alignment_a_preparation/gpu_runs/p12-full-timing-hgx03-20261012-01

python \
  slime/alignment_a_preparation/gpu_tools/p13_online/validate_lifecycle.py \
  --run slime/alignment_a_preparation/gpu_runs/infra-e00-UNIQUE_ID
```

该运行包含诊断奖励、旧图/重捕获、地址替换与 debug tensor dump，用于正确性，不当作性能计时。

`inspect_environment.py --run RUN_DIR` 保存安装版本、运行 PYTHONPATH 中关键源码 SHA、数据集 SHA、checkpoint 小型索引 SHA 及 GPU 身份；不在模型加载期间重新哈希全部 checkpoint。它记录静态路径解析，E01 另保存实际 optimizer 对象身份和 pinning 状态。

## E01：当前组合的自然 EOS 代理基线

```bash
python \
  slime/alignment_a_preparation/gpu_tools/infra_execution/run_baseline.py \
  --run-id infra-e01-UNIQUE_ID \
  --workload w1-eos --reward random --iterations 7 --warmup 2
```

仍使用本地原配置的 DAPO prompt、4 prompt×2 response、max response128/context512、StatelessAdam/random reward。它是系统代理基线，不代表长响应数学学习结果。`--reward dapo` 属于另一奖励负载，需另用 run ID 和独立解释。

- `results.json`：完整迭代、阶段分割、GPU-seconds、实际输出量和全 rank Graph 回放证据。
- `metrics/workload.jsonl`：实际响应长度、奖励、请求 seed/完成时间与 prompt 哈希。
- `metrics/actor-rank-*.jsonl`：训练 actor 方法和已有细分 span 的 host wall interval；不新增 CUDA 同步，嵌套区间不可相加冒充 GPU 时间。
- `metrics/optimizer-identity-rank-*.jsonl`：实际 optimizer 类/源码 SHA、CPU master 数量和 pinned 数量。
- `source-snapshots/`：冻结的工具及关键数值源码，运行结束时还检查源文件未变化。
- `job.log`、`state.json`、`memory-observations.jsonl`、`ray-head.json`、`handover.json`：日志、进程与资源交接。

Graph 审计 reset 发生于首个正式 iteration timer 启动之前，flush 发生于最后一轮 timer 结束之后；两次广播不计入 iteration 时间。正式运行拒绝纯 decode eager fallback。

`--profile-training` 是另一运行模式，只在选定一轮采集原有 P1 profiler；其时间不能用作正式性能结论。

`continue_e01.py` 可等待指定 E00 完成，调用独立生命周期验收，并确认 GPU 释放后启动 E01；失败或证据不完整时不启动下一阶段。

## CPU 验证

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
python -m pytest -q -p no:cacheprovider \
  slime/alignment_a_preparation/gpu_tools/infra_execution/test_measurement.py \
  slime/alignment_a_preparation/gpu_tools/infra_execution/test_optimizer_candidate.py \
  slime/alignment_a_preparation/gpu_tools/infra_execution/test_optimizer_comparison.py \
  slime/alignment_a_preparation/gpu_tools/infra_execution/test_candidate_validation.py \
  slime/alignment_a_preparation/gpu_tools/infra_execution/test_holdout.py
```

测试覆盖预热剔除、分配 GPU 分母、阶段/负载不完整拒绝、异常与返回值保持，以及图审计位于计时区间之外。CPU 结果不代替 GPU 数值门禁和真实基线。

## E03：CPU master 临时分配候选

```bash
python -u \
  slime/alignment_a_preparation/gpu_tools/infra_execution/run_optimizer_pairs.py \
  --series infra-e03-pairs-UNIQUE_ID
```

固定 3 对独立启动，顺序 C/O、O/C、C/O。每次 10 轮：前 3 轮保存 v0/v1/v2 训推 logprob，前两次实际更新的全部 FP32 CPU masters 与原实现的克隆结果逐 bit 对照；随后移除 shadow hooks，2 轮无转储预热，再计 5 轮正式时间。外部 NVML 采样不插入 CUDA 同步。

为隔离候选，所有启动使用同一固定长度 4 prompt×2 response、128 response tokens、诊断 0/1 奖励、请求级 seed。保存每个逻辑请求的完整 token 和 FP32 logprob 哈希，只有全部轨迹相同才解释为同工作量优化；该受控协议与 E01 的自然 EOS/random reward 分开报告。

事先固定采用条件：所有数值门禁通过、3 对整轮均改善、配对中位时间下降至少 2%。这是简单局部改动的工程筛选阈值，3 对不能代替广泛统计结论。失败停止序列，保留原始数据；无稳定收益则保持 reference。

候选只在 `--optimizer-variant inplace-mul` 时启用，默认仍为 reference。它继承原 StatelessAdam，只将新 `abs` 临时张量的 `mul` 改成 `mul_`；CPU FP32 以外拒绝启用。共享数值源码、determinism、线程数与 H2D/D2H 顺序均保留。`candidate-gates.json` 还包含从保存的真实输入片段独立重算的结果；样本重算与完整 master 的在线对照分别报告。

## E05：预留输入确认

```bash
python -u \
  slime/alignment_a_preparation/gpu_tools/infra_execution/run_holdout.py \
  --series infra-e05-holdout-UNIQUE_ID --expected-host ai_hgx_03
```

入口核实 E03 三对已完成并接受，保持选定 `optimizer_inplace.py` SHA 不变；数据在选型结束前预留，64 个 prompt 与选型 40 个 prompt 不重叠。顺序固定 C/O，`w1-eos`、诊断奖励、seed4321/4322、`enable_thinking=false`、max response128/context512，10 轮中前 3 轮门禁、2 轮无转储预热、5 轮正式。每侧实际使用 40 个预留 prompt、80 条 response。

协议、数据 SHA、选型证据 SHA 先保存；接受条件为所有数值门禁、全部 10 轮轨迹一致、C/O 源码及运行环境一致，以及候选正式中位数不回退。单对保留实验用于独立确认，不建立统计显著性。`comparison.json` 保留实际长度/结束状态，未观测到的 EOS 或尾部不能声称已覆盖。

`run_baseline.py` 的 `--prompt-data`、`--rollout-seed`、`--chat-template-kwargs` 可明确输入；manifest 保存实际值与数据 SHA，结束时重新核对。新身份记录包含 PID、CPU affinity、Torch threads、确定性开关和初始化写入开关。`validate_candidate.py` 检查实际 optimizer 类及归档来源，按每条 response 的实际长度逐 bit 检查 token 对应的有限 FP32 logprob；旧固定长度 E03 保持 128 长度约束。

全部 154 项 CPU 检查已通过。保留实验运行期间不修改冻结的 Python 源文件；查看最新 `state.json`、`job.log`、`ray-head.json` 和 `gpu-monitor.json` 获取实际状态与 PID。源码快照、原始输入及失败产物均保留。

截至 2026-10-22，E03 三对已接受（配对中位整轮下降 2.8518%），E05 在 ai_hgx_03 的一对独立保留确认通过（36.266546→34.606458 s，下降 4.5775%）。两组不合并为跨负载统计。实际响应全部截断到 128，没有提前 EOS/长尾覆盖。最新支持范围和原始证据见 [执行结果](../../../../docs/INFRA_EXECUTION_RESULTS_20261021.md)；结束时 GPU 已释放，未恢复保号。

## E06：rollout idle确认策略

```bash
python -u \
  slime/alignment_a_preparation/gpu_tools/infra_execution/run_idle_pairs.py \
  --series infra-e06-idle-UNIQUE_ID --expected-host ai_hgx_03
```

两对C/O、O/C，固定已接受的inplace-mul；监督入口自动向单次 `run_baseline.py` 传入 `--idle-policy reference/adaptive`；每轮`metrics/idle-poll.jsonl`记录实际策略、DP覆盖、freshness、耗时和idle结果。reference保留3s正常重试节奏，adaptive使用服务器时钟基线、50–500ms退避和连续两次新鲜零确认；两侧网络/未知load结构均明确失败。保留上层pending清理，禁止用跳过abort取得收益。

当前363项CPU回归通过（包含63项控制流与67项独立协议拒绝回归）；新GPU结果以series/comparison.json独立验收为准。所有Python源码在四次启动期间保持冻结，CPU pilot不得并行占用正式GPU节点CPU。完整协议见第二轮计划。

## E07 scratch pool

`run_scratch_pairs.py --series <new-infra-name> --expected-host ai_hgx_03 --idle-series <accepted-E06> --cpu-pilot <accepted-real-CPU-pilot>` runs two independent C/O, O/C starts with adaptive idle fixed. It independently reconstructs CPU raw evidence and binds shapes/configs/sources to E06. Real pool usage, exact update/logprob/trajectory gates and both positive pairs with median whole reduction >=2% are required.

E07 adds 80 CPU regression checks, all passed after installation; E06's 363 earlier checks remain separate. CPU pilot median paired reduction 11.9878% only qualifies the GPU experiment. See docs/INFRA_OPTIMIZATION_ROUND2_20261022.md for raw sources, scope and acceptance. Freeze all experiment Python files for the full four-start series.

E06 and E07 both completed and passed independent audits. E06 paired whole-iteration reduction median: 9.1026%; E07 (adaptive idle fixed) paired median: 4.7312%, with pairs 5.0330% / 4.4294%. These stage percentages are not combined. Actual scratch retention is 2.474609375 GiB across eight ranks, with every master covered and zero fallback/new allocations after the first step.

For a single authorized baseline run, opt in with `run_baseline.py --idle-policy adaptive --optimizer-variant scratch` plus the normal run/workload arguments. Defaults remain reference. GPU pair protocols and source files must stay byte-identical throughout each series. See the [round-two report](../../../../docs/INFRA_OPTIMIZATION_ROUND2_20261022.md) and E07 independent final audit（`independent-final-audit.json`） for scope and evidence.
