# Chameleon 对照实验

本入口消费 SOFT 原生 `generate` 生成的 v2 manifest 和各行的 spec。模型结构、数据、精度、优化器、训练步数和物理故障来自这些文件。Chameleon 使用 TP=1、DP+PP、Equation 8 及幸存 worker 的显存状态。正式报告不使用 tiny、CPU 回归或往返测试的数据。

## 生成配置与只读缓存

在共享目录指定输出路径。以下示例假定当前目录是 Chameleon 仓库，`SOFT_ROOT` 指向 SOFT checkout，两个仓库均可从正式镜像访问。生成 64 卡配置时将 `WORLD` 设为 64 并使用独立目录。已有正式 SOFT manifest 时，跳过第一条 generate 命令，直接引用它。

```bash
export PYTHONPATH="$PWD/src"
export WORLD=128
export OUT="/public/home/qianyj1/chameleon_e2e/paper$WORLD"
export REF="/public/home/qianyj1/soft_e2e/paper$WORLD"
python "$SOFT_ROOT/experiments/e2e_eval/eval.py" generate --world-size "$WORLD" --method soft --output-dir "$REF"
python -m chameleon eval-config --world-size "$WORLD" --manifest "$REF/manifest.json" --output-dir "$OUT"
python scripts/run_eval_matrix.py dry-run --config "$OUT/config.json" --cache-root "$OUT/data_cache"
```

在计划指定的 Megatron/DCU 镜像内执行导出。需要原始 bin/idx、tokenizer 和 SOFT 的 Python 依赖。导出调用原生参数解析器、tokenizer 和 GPTDataset。每个缓存对应一套 workload 和实际训练长度，独立的 `cache.json` 记录文件指纹、有效参数和前八个样本摘要。相同内容由不同故障行或重复使用，缓存不得在测量期间修改。导出先写入同一文件系统的临时目录，校验通过后一次性发布。每次正式运行前，每个计算节点都会重新校验四个数组的完整 SHA-256，控制器核对所有节点读取的清单摘要。缓存不存在或与参考不一致时，不会回退到合成数据。

```bash
python scripts/run_eval_matrix.py export --config "$OUT/config.json" --soft-root "$SOFT_ROOT" --cache-root "$OUT/data_cache"
```

## 在已有 Slurm allocation 内运行

先用 SOFT 的 `generate --mode smoke` 生成独立目录测试启动和注入，再运行 formal。完整默认矩阵每个 world 有 21 个模型、故障和 D 的组合，每个重复 3 次。矩阵驱动器串行使用给定 allocation，不申请或取消作业。也可以从 dry-run 输出中单独选一行，向 `launch_dcu.sh` 的 `--` 之前添加 `--dry-run` 展开容器命令。

```bash
python scripts/run_eval_matrix.py run --config "$OUT/config.json" --cache-root "$OUT/data_cache" \
  --jobid "$JOBID" --nodelist "$NODELIST"
```

每个 model/world 合同比较组在实际设备上搜索最小可训练 PP。只有静态容量下界或带 rank 日志且清理成功的训练 HBM OOM 可以淘汰候选。每个未排除的候选要跑最多 10 个完整训练步。通过后，单独启动 stage profiler，再重新初始化运行测量。选择依据在 `calibration/<group>/minimum-*.json` 及其引用的 `pp-search.json`。组内复用冻结布局。恢复 OOM 会保留原始行，驱动器用更大的合法 PP 从该组首行重测。`groups/*.json` 的 `attempts` 保留所有尝试，`comparison` 只列最终一轮的比较行。容量候选耗尽后，同组剩余行列入 `unmeasured`。被阻塞或失败的行在恢复执行时使用新的尝试目录。候选、冻结证明和测量引用同一个 `layout_id`，导入 SOFT 的 `config_id` 使用该值。若所有候选都不可行，应检查真实错误与排除证据，不要自动减小模型或 GBS。

单行运行可按配置中的 `run_id` 定位 D。提供额外 `--faults` 或 `--inter-fault-duration-s` 时会与参考行核对。新一轮测量须使用新输出目录，已有运行不会被覆盖。

## 计时与导入

- 正式测量以 controller 单调时钟和已提交的全局进度为界。每阶段使用前 10 个普通步的后 5 个，恢复后的首个新提交步单列。每次提交保存真实 forward 的样本 ID、loss-mask 数和 token/label/mask 内容摘要。
- 注入发生在安全点。多个目标构成同一事件，连续故障沿物理卡与当前 generation 映射。Equation 8 以原始 D 为分母，从可训练时间中扣除自上次提交以来的预计算、核验和候选评估耗时，再扣除各策略自己的预计迁移耗时。计时记录分别列出预计算、核验和决策时长。只有实际幸存状态缺少完整副本才标为 Abort。窗口不足、状态摘要不符或通信失败均保留诊断，不产生 Abort 的零吞吐。恢复后的第一次有效提交给一个 step credit，模拟时由 SOFT 根据同一阶段步速扣除。节点故障仅表示该节点的训练进程退出。
- 故障后的 dynamic 搜索保留原定的 DP、PP 和平衡分层范围。它先用每个 stage 的 1F1B 时间下界及 Equation 14 显存约束剪枝，再用完整队列的关键路径排除无法改进的布局。未设布局数量或搜索时间上限，正式运行记录实际搜索耗时。
- stage 的标定记录保留测量精度、设备、并行布局及原始 trace。迁移时间模型使用本机两张卡的有界消息标定，跨节点实际恢复成本另行测量。真实 HBM、跨节点 RCCL 与大模型搜索时间必须在目标集群确认。
- 完成并解析对应 SOFT 实测后，向同一个 manifest 导入 Chameleon 的测量文件。导入器核验工作负载、物理 trace、有效配置和数据/设备证据。没有 SOFT 同条件实测时，无法发布可比较的成功数字。不要一起导入旧 PP 的部分测量和升级 PP 后的结果。

```bash
python -m chameleon eval-report --soft-root "$SOFT_ROOT" --manifest "$REF/manifest.json" --groups "$OUT"/groups/*.json
```

`measurements/steps.csv`、`events.jsonl`、`measurements.json`、rank 日志和各次容量试验保存在各自 run 目录中。`$REF/coverage/chameleon-coverage.json` 记录每次尝试的 PP、状态、容量试验、错误日志，以及因容量耗尽而未运行的行。SOFT 只用最终比较行生成数值和图。若参考目录中已有选定比较组以外的 Chameleon 导入，报告会指出冲突文件，避免混入旧 PP。若要单独验证接口，可运行 `python scripts/check_soft_roundtrip.py --soft-root "$SOFT_ROOT"`。该命令在临时目录使用明确标记的 fixture，不会生成正式实验结果。
