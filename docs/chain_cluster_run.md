# Chameleon 14B 分段链运行单

在 `zz-login02` 从已通过 Git bundle 同步交付提交的本地仓库启动，无需连接 GitHub。将所有 `FULL_SHA` 换成交付的完整 40 位 SHA，将 `J1`、`J2` 换成当前用户已有的 Slurm 作业号。所有实验都在 tmux 内执行。

每条命令必须且只能指定一种作业参数。单作业用 `--jobid J1`，多作业用 `--jobids J1,J2`。列表用英文逗号分隔，不加空格，按优先顺序列出不同的作业号。除强制跨作业冒烟外，可按需增减列表中的作业或改用单作业。启动器仅使用显式指定的分配。

## 1. 独立工作树与两节点冒烟

从本地仓库打开新工作树。使用 Python 3.12 或更高版本。

```bash
df -h /public/home/qianyj1 &&
git worktree add --detach /public/home/qianyj1/harry/lxh/e2e_runs/chameleon-src-FULL_SHA FULL_SHA &&
tmux new-session -s chameleon-chain -c /public/home/qianyj1/harry/lxh/e2e_runs/chameleon-src-FULL_SHA
```

以下命令在该 tmux 窗口按阶段运行。重新连接使用 `tmux attach -t chameleon-chain`。每项均复查完整 SHA 和工作区干净，启动前只读验签共享缓存。写入大文件前检查至少有 30 GB 可用。

**跨作业冒烟**用以下命令。`--split-smoke` 仅适用于 `smoke`，必须指定恰好两个作业，强制每个作业各提供一个不同的空闲节点。两者默认各需至少 77 分钟余时。任一作业无法提供节点时停止。核对终端的两条 `NODE` 记录分别对应两个作业，物理 rank 范围为 0–7 和 8–15。

```bash
python3 -B scripts/chain_run.py smoke --jobids J1,J2 --split-smoke --expect-sha FULL_SHA
```

冒烟实际跨两个作业时，训练前会在同一对镜像容器内先运行 16 卡 `torch.distributed` 通信检查，沿用正式链的 NU 环境和 NCCL 后端，预计增加 1–2 分钟。每卡输入全局 rank 加 1。先做一次全局求和，再用两个节点的本地 0 号卡做一次子组求和。每个参与者都校验结果。终端和 `logs/cross-job-nccl.log` 应显示 `world[16]` 的和为 136、`subgroup[0,8]` 的和为 10，以及两次 `rank0_elapsed_ms`。耗时按 rank 0 单次调用前后同步 GPU 计时，包含首次通信初始化。

通信错误、数值错误或超时都会终止本次冒烟。两项通信校验、后续训练恢复和归档校验全部通过后，终端依次打印 `SMOKE OK` 和 `Verified cross-job smoke`。

**单作业兼容命令**适用于一个作业可提供两个空闲节点的情形。此命令只验证单作业路径。

```bash
python3 -B scripts/chain_run.py smoke --jobid J1 --expect-sha FULL_SHA
```

8 层，TP1×PP8×DP2，GBS256。提交 20 步后注入第一次单卡故障，首个窗口结束后注入第二次。两次均按上次已提交布局的活动物理卡映射。两次恢复、后续提交及归档校验成功后应看到 `SMOKE OK`。训练预计 12–25 分钟，含启动、校准和预计算的单作业调度估值为 45 分钟。列出多个作业时另预留 2 分钟用于通信检查。

冒烟和正式链共用 SOFT 提交 `5358fc663b423f0dee5a85ab2128abdc1b8bc2c0` 的 v2 随机流。启动器在首个 Slurm step 前校验 `configs/faults/v2/SHA256SUMS` 和所选流。每次故障按当前活动物理卡映射同一个选择值，因此不同系统的目标卡号可能不同。

各规模的 t0 均为 20 步无故障训练。从 `chain_summary.json` 读取 `t0.first_batch_sha256` 和 `t0.steps_2_20_s`，供离线对比。主链无需提供 t0 凭据。每步的 `learning_rate` 为该次优化器更新实际使用的值。

### 余时和选点

每项启动前，入选作业必须为 `RUNNING`，且各自余时至少为该项预计耗时加安全余量。下表均为保守的单项调度估值，单位为分钟。可用 `--estimate-minutes` 覆盖单项估值，取整数且至少为 1。用 `--margin-minutes` 调整余量，取非负整数，默认 30。组内各条链分别检查余时。

| 项目 | 默认估值 | 默认最低余时 |
|---|---:|---:|
| 两节点冒烟，单作业 / 多作业 | 45 / 47 | 75 / 77 |
| 任一规模 t0 | 20 | 50 |
| 64 卡 A / B | 65 / 55 | 95 / 85 |
| 128 卡 A / B | 90 / 65 | 120 / 95 |
| 256 卡 A / B | 140 / 100 | 170 / 130 |

每项都对各合格作业分别启动一次 `check_idle.py` 探测，实测后排除坏节点。脚本按规模记住最近一次成功的 t0 节点组（没有 t0 时用首次成功的节点组）和上次成功的组合。跨命令复用也只限本次显式指定且通过检查的作业中仍空闲的节点，无需额外参数。

优先复用同规模的节点组。无法整组复用时，按列表顺序先取满当前作业可用的空闲节点，再从后续作业补足。节点去重后按主机名排序，每节点连续分配 8 个物理 rank。节点不足时停止。

每个入选作业各起一个训练 step，共用同一个 TCP 会合端点，所有 `srun` 的标准输入接 `/dev/null`。每条正式链从 TP1×PP32 开始，每副本 128 个微批。使用本次节点上的原生 14B TP1 实测输入，标定和预计算分别计时。组内两项间隔至少 15 秒。

## 2. 64 卡，8 节点

DP2，GBS256，式 8 的 D 为 2400 秒，学习率衰减 92 步。先跑 t0，随后依次运行 A-11-w64、B-11-w64。

```bash
python3 -B scripts/chain_run.py t0 --world-size 64 --jobids J1,J2 --expect-sha FULL_SHA &&
sleep 15 &&
python3 -B scripts/chain_run.py primary --world-size 64 --jobids J1,J2 --expect-sha FULL_SHA
```

## 3. 128 卡，16 节点

DP4，GBS512，D 为 1200 秒，学习率衰减 164 步。先跑 t0，随后依次运行 A-11-w128、B-11-w128。

```bash
python3 -B scripts/chain_run.py t0 --world-size 128 --jobids J1,J2 --expect-sha FULL_SHA &&
sleep 15 &&
python3 -B scripts/chain_run.py primary --world-size 128 --jobids J1,J2 --expect-sha FULL_SHA
```

## 4. 256 卡第一组，32 节点

DP8，GBS1024，D 为 600 秒，学习率衰减 308 步。先跑 t0，随后依次运行 A-11、B-11。

```bash
python3 -B scripts/chain_run.py t0 --world-size 256 --jobids J1,J2 --expect-sha FULL_SHA &&
sleep 15 &&
python3 -B scripts/chain_run.py primary --world-size 256 --jobids J1,J2 --expect-sha FULL_SHA
```

## 5. 256 卡第二组，32 节点

第二组为 A-22、A-33，按需补跑。可重新指定合计能提供 32 个空闲节点的作业列表。

```bash
python3 -B scripts/chain_run.py errorbars --world-size 256 --jobids J1,J2 --expect-sha FULL_SHA
```

## 6. 单条运行、续跑和交接

单条运行时同时指定对应规模和链名。恢复整组时沿用原提交、规模和分组，将 `SUITE_DIR` 换成该组之前打印的 `SUITE` 目录。

```bash
python3 -B scripts/chain_run.py --only B-11-w64 --world-size 64 --jobids J1,J2 --expect-sha FULL_SHA
python3 -B scripts/chain_run.py primary --world-size 64 --resume SUITE_DIR --jobids J1,J2 --expect-sha FULL_SHA
```

每项在 `/public/home/qianyj1/harry/lxh/e2e_runs/chameleon-chain-…/` 下独立建目录，输出 `chain_summary.json`、`measurements/events.jsonl`、`faults.csv`、`report.md`、配置和序列。`provenance.json` 记录每个节点的 `jobid`、`step_id` 和作业余时，`report.md` 标明节点组合变化。每项结束即生成同名 tar.gz 和 SHA-256，启动脚本自动复核。可在 `SUITE` 目录中单独复核交接文件。

```bash
sha256sum -c *.tar.gz.sha256
```

续跑仅跳过已有成功标记且归档校验通过的项。未完成的链在新目录从头运行，不拼接，不删除原目录。迁移、校准、预热或流水线 P2P 卡住或超时时立即停下并报告，保留 `RUN/logs/` 和原始记录，不继续补跑。

异常清理时只取消已确认属于本次运行的 `jobid.step_id`。无法确认归属时只终止本次启动的 `srun` 进程。任何情况下都不取消整个共享作业。

## 7. 恢复步墙钟对账

在 `measurements/events.jsonl` 的 `chain_recovery` 或 `chain_summary.json` 的对应故障中，按 `sum(commit_breakdown_s.values()) + residual_s = commit_interval_s` 核对。残差保留正负号。计时从物理 rank 0 上一次提交到本次提交，控制器与 rank 0 同机，采用同一单调时钟。

- `harness_s` 汇总分项中所有 `harness_` 项。事件序列化写入、刷新、控制器校验和各次等待分列。同步等待可能包含其他卡尚未完成的工作。`harness_staged_validation_s` 专指所有目标报告新组就绪后，控制器逐卡核验参数归属和进程身份的时间。上次提交后的写盘计入本次间隔，本次提交后的写盘归入下一间隔。
- `model_rebuild_s` 和 `optimizer_rebuild_s` 分别计新布局的模型参数绑定和 AdamW 状态重建。`memory_allocate_s` 计接收张量分配，`memory_release_s` 计安装新状态时释放旧引用，`send_buffer_prepare_s` 计发送缓冲区准备。这些是主机调用墙钟，缓存分配器可能复用显存。未增加 GPU 同步或强制清空缓存。改道复用原状态，重建与迁移分配为零。
- `worker_max_s` 给出跨卡单项最大值，便于识别 rank 0 本地无分配、其他卡有分配的情况。它与 `harness_s` 都不参与再次加总。
- 原有 `phases` 为包含子阶段的旧计时。`R_wall_s` 仍从故障信号计至恢复提交，`wall_minus_phase_sum_s` 和 `unattributed_s` 仍按原有阶段计算。对账只加总 `commit_breakdown_s`，不从既有指标扣除 harness。

## 8. GPT 单次故障实验 v5

每次选择一个模型和一个 `--only` 用例，沿用上文的提交、作业和归档校验。每个用例从头训练。启动器从 `contracts/burst_v5.json` 读取对应模型的缓存目录，核验 `SHA256SUMS`、模型名、词表和样本元数据，将本次缓存摘要写入配置。

| 模型 | 卡数 | GBS | 初始布局 | 每副本微批数 | 可选用例 |
|---|---:|---:|---|---:|---|
| `g6b7` | 64 | 256 | TP1 × PP8 × DP8 | 32 | S1、S2、S4、S8 |
| `g13b` | 128 | 512 | TP1 × PP16 × DP8 | 64 | S1、S4、S8、S16 |
| `g30b` | 256 | 1024 | TP1 × PP32 × DP8 | 128 | S1、S8、S16、S32 |

```bash
python3 -B scripts/chain_run.py primary --world-size 64 --model g6b7 --burst-v5 --only S2 --initial-pp 8 --jobid J1 --expect-sha FULL_SHA
```

三个模型均使用 MHA、全维度 LayerNorm（含偏置）、4 倍宽度的 GELU 前馈层和可学习绝对位置嵌入。词表为 51200，输入与输出权重独立，线性层无偏置。使用全层重计算和 0.1 的 dropout。

固定 TP1。`--initial-pp` 在 64、128、256 卡上分别默认为 8、16、32，须整除卡数且不超过层数。初始布局仍须通过原有显存预算检查。每副本微批数为初始 PP 的 4 倍。续跑时需保持初始 PP 一致。

共同起点实验中，SOFT、ResiHP 和 NCCLX 使用 TP8 × DP2。Chameleon 保留上表的独立起点，同一规模四档故障使用相同配置，故障后按原生策略决策。`provenance.json` 与 `chain_summary.json` 均记录 `initial_tp`、`initial_pp`、`initial_dp`、`initial_microbatches_per_replica` 及 `initial_layout`。显式改变初始 PP 的对照组应单独汇总。

健康训练提交 6 步。第 4–6 步提交间隔的中位数用于计算 `Q0` 和故障注入偏移。第 7 步同时注入指定物理卡故障，恢复后重放该步样本。第 8–9 步计为余波。稳态从第 10 步开始，取首个 CV 不超过 3% 的 3–6 步窗口，最晚在第 15 步结束。若仍超限，报告标记 `high_cv`。
