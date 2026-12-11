# Chameleon 四级 Weak Scaling 实施计划

在 `exp/eval-256-atomic` 的 `221237d` 基线上实现。代码和测试归属 Chameleon。SOFT 提供 v4 spec、原子窗口、物理故障轨迹和最终报告。四规模联调使用 SOFT 后续冻结提交与仓库外临时目录。实施及验收使用本地 CPU。

## 运行矩阵和缓存

| world_size | cluster.nodes | 本仓物理运行 | 缓存目录 |
|---:|---:|---|---|
| 32 | 4 | 8b 的 no_fault、single_gpu | 32g/8b |
| 64 | 8 | 同上 | 64g/8b |
| 128 | 16 | 同上 | 128g/8b |
| 256 | 32 | 现有 10 个，14b single_gpu 门禁在首位 | 256g/{model} |

1. 给 `eval-config` 和 `scripts/run_eval_matrix.py` 接入四档 `--world-size`。默认从 manifest 或 config 取值，在发布缓存或调度前校验规模与节点数。
2. 三个小规模从 SOFT 读取 8b 的固定工作负载，GBS 等于卡数，重算关闭，repeat 为 0。no_fault 运行 5 步，取第 3–5 步。single_gpu 运行 7 步，第 3 步前注入 rank 13，取第 5–7 步。Chameleon 记录本机原生 TP=1 和实测可行 PP。
3. 复用节点选择函数。过滤当前用户 RUNNING 且节点数至少为 N/8 的作业，按节点数、数值 JOBID 双降序选择。用 srun --overlap 运行 check_idle.py，排除黑名单，按字母序取前 N/8 个 TRUE_IDLE；不足则 blocked。
4. 新缓存写到 `<cache-root>/{world_size}g/{model}`。同规模、同模型共用已验证的参考数据。保留原先 256 卡缓存。

以下命令在 Chameleon 仓执行，`OUT` 指向仓库外的绝对路径，`SOFT_MANIFEST` 指向同规模的 v4 manifest。给 `eval-config` 附加 `--dry-run` 可先预览配置。

```bash
N=32
python -m chameleon eval-config --world-size "$N" --manifest "$SOFT_MANIFEST" --output-dir "$OUT/${N}g"
python scripts/run_eval_matrix.py dry-run --world-size "$N" --config "$OUT/${N}g/config.json" --cache-root "$OUT/cache"
```

## 固定策略与累积故障

每个物理运行仅在 D=1800 秒选择策略。预期 SOFT v4 的 `contract.mtbf_s` 和 Chameleon 的 `applicable_intervals_s` 表示本规模实际投影间隔。对六档参考 MTBF（600、1800、3600、7200、30960、78480 秒），实际间隔为参考值乘 256/N。运行记录保留固定 D 的来源。对已有 256 卡单档记录，核实配置和原始决策证据后另存兼容导出。

成功的 single_gpu 记录用首次恢复后的物理 rank 集合验证 `continuous_policy.rule=all_survivors`。可核对的原子成本包括恢复墙钟与分项、稳态步时、有效 tokens、启动和退出时间。SOFT 对每档参考 MTBF 使用统一总墙钟 H=8×MTBF₂₅₆，安排 1、2、4、8 次累积永久失卡，从这些成本计算吞吐、ETTR、恢复耗时和 SOFT/Chameleon 加速比。

## 本地验收

1. 用合成 spec 验证三个小规模、参数冲突、缓存隔离、节点门槛和测量写出。以现有 256 卡用例核对顺序、窗口、三次导出及十条训练命令。
2. 从两个 CLI 走通各规模 dry-run，使用本地占位主机和调度命令拦截。运行 Chameleon CPU 单测，实际结果记录于 `docs/PROGRESS.md`。
3. SOFT 四规模 v4 合同冻结后，以冻结提交的 manifest 验证真实导入、simulate 和 report。用合成记录检查 24 个单故障投影点及无故障参照，逐点核验有效吞吐、ETTR、恢复墙钟和加速比。
