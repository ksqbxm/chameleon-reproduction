# Chameleon 8B 故障恢复交接

本地只做了 CPU 验证与历史数据回放。新版本的 DCU 结果以本页流程产生的 measurements.json 为准。[本地合同及超参数核对表](../contracts/8b/README.md)列出了原始工作负载、样本口径和同步约定。

## 执行环境

- 在 zz-login02 上使用 Python 3.12 或更高版本、Git、Bash、Slurm 和已有分配。使用单独的新检出目录，确认能运行本地脚本和计算节点上的容器。不要改动各系统已有工作区。
- 固定分支为 `codex/chameleon-recovery-v2`。用交付消息中的 40 位远端 SHA 替换命令中的 `PINNED_SHA`。使用固定值能检测后续分支移动。脚本会核对 HEAD 和所有未跟踪及已修改文件。
- 默认只读 `/public/home/qianyj1/harry/lxh/e2e_runs/ws4-20261211-v2/shared_cache` 下的 `32g/8b` 和 `64g/8b`。可用 `--cache-root` 指向同结构的已有缓存。先核对合同、五个数组和两个元数据文件的 SHA-256，固定 cache.json 摘要。各计算节点再次验签，控制器检查有效配置、样本顺序和内容锚点。缺文件、验签失败或环境不符时停止，不导出或修改样本。
- 正式运行即使只选单项也会在首个 step 前检查两种规模，列出全部缺失文件，文件齐全后汇总验签错误。诊断只核对正式 single32 使用的 32 卡缓存。所有产物在 `/public/home/qianyj1/harry/lxh/e2e_runs/` 下新建目录，每项启动前要求至少 200 GB 可用空间（200,000,000,000 字节）。
- 全程锁定同一个至少有 8 个节点的 RUNNING 分配。优先使用命令行 `--jobid`、当前 Slurm 分配或唯一符合条件的分配。有歧义时列出可选 ID 并停止。每项先排除 `a14r4n15`，再用 check_idle.py 实测其余节点，32 卡取 4 个 TRUE_IDLE 节点，64 卡需 8 个。仅启动 srun step，标准输入均接 /dev/null，不取消分配。
- 正式运行关闭逐操作计时、预演和状态摘要校验，检查 TORCH_COMPILE_DISABLE=1。独立的 transfer calibration、profile、容量验证和候选预计算发生在训练开始前。precompute_s 包含所有初始单卡故障位置的方案生成，计入启动成本。

## 启动命令

先在 zz-login02 创建独立工作树。将 PINNED_SHA 全部替换为执行单中的完整提交号。dry-run 核对检出、缓存和空间并打印命令。正式启动才实测节点。

```bash
cd /public/home/qianyj1/harry/lxh/e2e_runs &&
git clone --branch codex/chameleon-recovery-v2 --single-branch https://github.com/ksqbxm/chameleon-reproduction.git chameleon-code-PINNED_SHA &&
cd chameleon-code-PINNED_SHA &&
git checkout --detach PINNED_SHA &&
python3 -B scripts/recovery_matrix.py dry-run --expected-commit PINNED_SHA
```

预检成功后在同一目录运行默认三项。

```bash
python3 -B scripts/recovery_matrix.py run --expected-commit PINNED_SHA
```

可将 `run` 换为下表任一单项，也可以省略 `run` 执行默认三项。初始 TP1 × PP8，保留原切分，不在容量不足时提高初始 PP。动态并行恢复可重选 PP、DP 和非均匀切分。

| 单项 | 场景 | 正式提交数 | 稳态窗口 | 故障 | 预计分钟 |
|---|---|---:|---|---|---:|
| nofault32 | no_fault | 5 | 3、4、5 | 无 | 7–12 |
| single32 | single_gpu | 7 | 5、6、7 | 第 2 步提交后杀物理 rank 13 | 联跑 6–12，单跑 8–16 |
| single64 | single_gpu | 7 | 5、6、7 | 同上 | 10–20 |

估时依据为旧 T6 的 32 卡启动约 210 秒，7 次提交间隔合计约 203 秒，未含完整退出。新版跨节点校准、容量试跑、网络与打包会影响实际时间。上表仅供排期，不含等待资源。联跑时 single32 复用 nofault32 冻结的布局，并保留配对 ETTR。单独启动不会借用其他目录的对照。

控制器及 TCPStore 分别动态绑定端口。逐项检查 `control/shutdown.json` 及测量中的 `shutdown`，要求所有 agent 返回、worker 已退出、端口没有监听且可重新绑定、step 退出码为 0。任何一项失败即停止。每项结束后单独写入 `单项名.tar.gz` 和 `单项名.tar.gz.sha256`，失败时也保留已有证据。联跑只在相邻项间等待 15 秒。可在打印的 Matrix directory 内运行 `sha256sum -c *.tar.gz.sha256`。

## 条件诊断

查看终端的 `single32 policy=...`，或在 `32g/formal-report.json` 的 formal 数组中找到 case_id 为 single_gpu 的 policy。只有 dynamic 才运行下面的命令，预计 8–15 分钟。rerouting 直接跳过，缺失或不一致时先排查。按提示粘贴该次 Matrix directory 打印的 chameleon-run-... 完整路径。非交互调用可追加 `--formal-dir FORMAL_DIR`。

```bash
python3 -B scripts/recovery_matrix.py rerouting-diag --expected-commit PINNED_SHA
```

脚本核对同一提交、清洁检出记录、工作负载、注入位置、选择结果和缓存。若正式已选改道，直接退出且不创建目录。尚无决策证据时不能诊断。动态已选但随后迁移失败时，仍可根据记录复查改道。只有独立诊断配置加 `--debug-force-rerouting` 才覆盖执行策略，保留正常评分和显存过滤。诊断不计入 ETTR 或正式对比。另一开关 `--debug-validate-state` 仅用于单独的无恢复计时校验，与强制改道互斥。

## 读报告

- 每个规模完成后打印报告路径。32g/formal-report.json 包含 32 卡记录，联跑时 64g/formal-report.json 汇总三项。chameleon-diagnostic-.../32g/diagnostic-report.json 只含诊断。若任务失败，先查同一目录内已发布的报告、error_evidence、error.log 和 attempts/0。保留现场，重新执行会新开目录。
- 可用 `python3 -B scripts/recovery_report.py FORMAL_DIR` 只读重建汇总并打印。也可传完整诊断目录。每行 source 指向原始 measurements.json。查看 complete、oom、rerouting_completed。未完成且无 OOM 证据时 oom 留空。
- candidates 逐项显示预测步时、切换时间、显存、可行性、式 8 分数和拒绝理由。selector_policy 与 selection_reason 给出原选择，policy 为实际执行，诊断的 execution_reason 解释强制覆盖。peak_relative_error 是估算与故障后训练步最大 allocated 的差除以实测；reserved、恢复期峰值另列。误差为小数，绝对值 ≤ 0.10 为改道目标。
- 检查 elapsed_before_decision_s ≤ 1。它包含检测、幸存者元数据绑定及候选评估。decision_s 从开始评估到选定，二者有重叠。comm_init_s 已含 actual_training_group_install_s。可相加的项为 detection_s、decision_s、comm_abort_s、comm_init_s、state_transfer_s、recovery_step_s 和 unattributed_s。recovery_return_s 截止到恢复安装返回，wall_s 截止到首个有效提交，recovery_credit_steps=1。net_s 为扣掉一次故障后 t_s 的非负净值。
- loss 为逐步原值，loss_delta_vs_T6 在相同执行路径上逐步比对历史诊断。动态或无故障只对照前两步。跨拓扑的浮点规约顺序可能改变。32 卡无故障对照完整提交间隔与 Eq.9 的计算估算，step_relative_error 为有符号比例。绝对步时 2.6 秒、改道后 1.25 倍、恢复约 23 秒仅供参考。
- 全程有效进度按提交样本数除以启动、全部提交间隔和退出时间之和。Chameleon 提交间隔已经包含恢复。T2 Megatron ckpt 的重启暂停单独计入，恢复 credit 为 0，故障到首个提交另加重启后的实际首步。vs_ckpt_ratio 为 Chameleon 除以过渡基线。该基线只适用于 32 卡，运行时和并行配置不同。64 卡没有同规模无故障参考和 ckpt 对照，不外推。
