# Chameleon 14B 分段链运行单

在 zz-login02 上使用已经同步过交付提交的本地 Git 仓库和已有的 RUNNING 分配。将所有 `FULL_SHA` 换成交付的完整 40 位 SHA。可在每次启动命令末尾加 `--jobid 具体编号`。省略时选择节点数足够的最大分配，先用 check_idle.py 实测，再选空闲节点。只启动 step，标准输入接 /dev/null，绝不取消共享作业。

## 1. 独立工作树与两节点冒烟

从本地仓库打开新工作树。使用 Python 3.12 或更高版本。

```bash
df -h /public/home/qianyj1 &&
git worktree add --detach /public/home/qianyj1/harry/lxh/e2e_runs/chameleon-src-FULL_SHA FULL_SHA &&
tmux new-session -s chameleon-chain -c /public/home/qianyj1/harry/lxh/e2e_runs/chameleon-src-FULL_SHA
```

以下命令在该 tmux 窗口按阶段运行。重新连接使用 `tmux attach -t chameleon-chain`。每项均复查完整 SHA 和工作区干净，启动前只读验签共享缓存。写入大文件前检查至少有 200 GB 可用。

```bash
python3 -B scripts/chain_run.py smoke --expect-sha FULL_SHA
```

8 层，TP1×PP8×DP2，GBS256。提交 20 步后故障 rank 7，首个窗口结束后故障 rank 10。无扩窗时第二次故障前已提交 26 步。两次恢复、后续提交及归档校验成功后应看到 `SMOKE OK`。预计 12–25 分钟，另计启动、校准和预计算。

## 2. 256 卡 t0

```bash
python3 -B scripts/chain_run.py t0 --expect-sha FULL_SHA
```

记录输出的 `RUN` 路径，后面作为 `CHAMELEON_T0_RUN`。20 步无故障，预计 8–15 分钟。暂缺 SOFT t0 时可独立运行。正式链开跑前用 `SOFT_T0_EVENTS` 指定 SOFT t0-14b 原始 `measurements/events.jsonl` 的绝对路径。以 256 卡首步实际样本见证复算首批摘要，只有一致时才放行，不比较步长和 loss。

## 3. 分组运行

第一组默认顺序为 A-11、B-11。每条链从初始配置开始，使用本次集群原生 14B TP1 标定，校准、候选预计算耗时单列。组内固定同一分配、节点及顺序，两项间隔至少 15 秒。A 系列每条约 60–110 分钟，B-11 约 35–70 分钟，另为每次标定和预计算预留 10–30 分钟。

```bash
python3 -B scripts/chain_run.py primary --expect-sha FULL_SHA --t0 CHAMELEON_T0_RUN --soft-t0 SOFT_T0_EVENTS
```

第二组为 A-22、A-33，按需补跑，可以使用另一次 32 节点分配。

```bash
python3 -B scripts/chain_run.py errorbars --expect-sha FULL_SHA --t0 CHAMELEON_T0_RUN --soft-t0 SOFT_T0_EVENTS
```

单条运行可将下例链名换成任一冻结序列。恢复整组时将 `SUITE_DIR` 替换为该组之前打印的 `SUITE` 目录。如恢复第二组，改用 `errorbars`。

```bash
python3 -B scripts/chain_run.py --only B-11 --expect-sha FULL_SHA --t0 CHAMELEON_T0_RUN --soft-t0 SOFT_T0_EVENTS
python3 -B scripts/chain_run.py primary --resume SUITE_DIR --expect-sha FULL_SHA --t0 CHAMELEON_T0_RUN --soft-t0 SOFT_T0_EVENTS
```

## 4. 交接

每项在 `/public/home/qianyj1/harry/lxh/e2e_runs/chameleon-chain-…/` 下独立建目录，输出 `chain_summary.json`、`measurements/events.jsonl`、`faults.csv`、`report.md`、配置、序列和来源信息。每项结束即生成同名 tar.gz 和 SHA-256，启动脚本自动复核。可在 `SUITE` 目录中单独复核交接文件。

```bash
sha256sum -c *.tar.gz.sha256
```

续跑仅跳过已有成功标记且归档校验通过的项。未完成的链在新目录从头运行，不拼接，不删除原目录。迁移、校准、预热或流水线 P2P 卡住或超时时立即停下并报告，保留 `RUN/logs/` 和原始记录，不继续补跑。
