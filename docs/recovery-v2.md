# Chameleon 8B 故障恢复交接

本地只做了 CPU 验证与历史数据回放。新版本的 DCU 结果以本页流程产生的 measurements.json 为准。[本地合同及超参数核对表](../contracts/8b/README.md)列出了原始工作负载、样本口径和同步约定。

## 执行环境

- 在 zz-login02 上使用 Python 3.12 或更高版本、Git、Bash、Slurm 和已有分配。使用单独的新检出目录，确认能运行本地脚本和计算节点上的容器。不要改动各系统已有工作区。
- 固定分支为 `codex/chameleon-recovery-v2`。用交付消息中的 40 位远端 SHA 替换命令中的 `PINNED_SHA`。使用固定值能检测后续分支移动。脚本会核对 HEAD 和所有未跟踪及已修改文件。
- 默认只读 `/public/home/qianyj1/harry/lxh/e2e_runs/ws4-20261211-v2/shared_cache` 下的 `32g/8b` 和 `64g/8b`。可用 `--cache-root` 指向同结构的已有缓存。先核对合同、五个数组和两个元数据文件的 SHA-256，固定 cache.json 摘要。各计算节点再次验签，控制器检查有效配置、样本顺序和内容锚点。缺文件、验签失败或环境不符时停止，不导出或修改样本。
- 所有输出由脚本在 `/public/home/qianyj1/harry/lxh/e2e_runs/` 下创建新目录。可用空间必须超过 200 GiB。无需写 checkpoint，不删除旧数据。作业内节点按 check_idle.py 的当次结果选择，可传 `--jobid` 指定已有分配。无需取消共享作业。
- 正式运行关闭逐操作计时、预演和状态摘要校验，检查 TORCH_COMPILE_DISABLE=1。独立的 transfer calibration、profile、容量验证和候选预计算发生在训练开始前。precompute_s 包含所有初始单卡故障位置的方案生成，计入启动成本。

## 启动命令

在新检出目录执行以下命令，每次调用都核对交付 SHA。dry-run 只校验并打印发射命令，不申请计算节点。

```bash
python3 -B scripts/recovery_matrix.py dry-run --expected-commit PINNED_SHA
python3 -B scripts/recovery_matrix.py run --expected-commit PINNED_SHA
```

默认按下表顺序执行。若分配大小不同，可分别追加 `--world-size 32` 或 `--world-size 64`。初始 TP1 × PP8，保留原切分，不在容量不足时提高初始 PP。动态并行恢复可重选 PP、DP 和非均匀切分。

| 规模 | 场景 | 正式提交数 | 稳态窗口 | 故障 |
|---|---|---:|---|---|
| 32 | no_fault | 5 | 3、4、5 | 无 |
| 32 | single_gpu | 7 | 5、6、7 | 第 2 步提交后杀物理 rank 13 |
| 64 | single_gpu | 7 | 5、6、7 | 同上 |

## 条件诊断

先查看正式 32 卡 single_gpu 的 policy。已选 rerouting 时无需运行诊断。选中 dynamic 后，用正式 run 打印的整个 chameleon-run-... 目录替换 `FORMAL_DIR`，包括单独跑 32 卡时的目录。

```bash
python3 -B scripts/recovery_matrix.py diagnose --expected-commit PINNED_SHA --formal-dir FORMAL_DIR
```

脚本核对同一提交、清洁检出记录、工作负载、注入位置、选择结果和缓存。若正式已选改道，直接退出且不创建目录。尚无决策证据时不能诊断。动态已选但随后迁移失败时，仍可根据记录复查改道。只有独立诊断配置加 `--debug-force-rerouting` 才覆盖执行策略，保留正常评分和显存过滤。诊断不计入 ETTR 或正式对比。另一开关 `--debug-validate-state` 仅用于单独的无恢复计时校验，与强制改道互斥。

## 读报告

- 每个规模完成后打印报告路径。32g/formal-report.json 包含 32 卡记录，联跑时 64g/formal-report.json 汇总三项。chameleon-diagnostic-.../32g/diagnostic-report.json 只含诊断。若任务失败，先查同一目录内已发布的报告、error_evidence、error.log 和 attempts/0。保留现场，重新执行会新开目录。
- 可用 `python3 -B scripts/recovery_report.py FORMAL_DIR` 只读重建汇总并打印。也可传完整诊断目录。每行 source 指向原始 measurements.json。查看 complete、oom、rerouting_completed。未完成且无 OOM 证据时 oom 留空。
- candidates 逐项显示预测步时、切换时间、显存、可行性、式 8 分数和拒绝理由。selector_policy 与 selection_reason 给出原选择，policy 为实际执行，诊断的 execution_reason 解释强制覆盖。peak_relative_error 是估算与故障后训练步最大 allocated 的差除以实测；reserved、恢复期峰值另列。误差为小数，绝对值 ≤ 0.10 为改道目标。
- 检查 elapsed_before_decision_s ≤ 1。它包含检测、幸存者元数据绑定及候选评估。decision_s 从开始评估到选定，二者有重叠。comm_init_s 已含 actual_training_group_install_s。可相加的项为 detection_s、decision_s、comm_abort_s、comm_init_s、state_transfer_s、recovery_step_s 和 unattributed_s。recovery_return_s 截止到恢复安装返回，wall_s 截止到首个有效提交，recovery_credit_steps=1。net_s 为扣掉一次故障后 t_s 的非负净值。
- loss 为逐步原值，loss_delta_vs_T6 在相同执行路径上逐步比对历史诊断。动态或无故障只对照前两步。跨拓扑的浮点规约顺序可能改变。32 卡无故障对照完整提交间隔与 Eq.9 的计算估算，step_relative_error 为有符号比例。绝对步时 2.6 秒、改道后 1.25 倍、恢复约 23 秒仅供参考。
- 全程有效进度按提交样本数除以启动、全部提交间隔和退出时间之和。Chameleon 提交间隔已经包含恢复。T2 Megatron ckpt 的重启暂停单独计入，恢复 credit 为 0，故障到首个提交另加重启后的实际首步。vs_ckpt_ratio 为 Chameleon 除以过渡基线。该基线只适用于 32 卡，运行时和并行配置不同。64 卡没有同规模无故障参考和 ckpt 对照，不外推。
