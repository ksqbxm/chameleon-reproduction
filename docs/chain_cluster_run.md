# Chameleon 14B 分段链运行单

在 zz-login02 上使用已经同步过交付提交的本地 Git 仓库和已有的 RUNNING 分配。将所有 `FULL_SHA` 换成交付的完整 40 位 SHA。可在每次启动命令末尾加 `--jobid 具体编号`。省略时选择节点数足够的最大分配，先用 check_idle.py 实测，再选空闲节点。只启动 step，标准输入接 /dev/null，绝不取消共享作业。

## 1. 独立工作树与两节点冒烟

从本地仓库打开新工作树。使用 Python 3.12 或更高版本。

```bash
df -h /public/home/qianyj1 &&
git worktree add --detach /public/home/qianyj1/harry/lxh/e2e_runs/chameleon-src-FULL_SHA FULL_SHA &&
tmux new-session -s chameleon-chain -c /public/home/qianyj1/harry/lxh/e2e_runs/chameleon-src-FULL_SHA
```

以下命令在该 tmux 窗口按阶段运行。重新连接使用 `tmux attach -t chameleon-chain`。每项均复查完整 SHA 和工作区干净，启动前只读验签共享缓存。写入大文件前检查至少有 30 GB 可用。

```bash
python3 -B scripts/chain_run.py smoke --expect-sha FULL_SHA
```

8 层，TP1×PP8×DP2，GBS256。提交 20 步后注入第一次单卡故障，首个窗口结束后注入第二次。两次均按上次已提交布局的活动物理卡映射。两次恢复、后续提交及归档校验成功后应看到 `SMOKE OK`。预计 12–25 分钟，另计启动、校准和预计算。

冒烟和正式链共用 SOFT 提交 `5358fc663b423f0dee5a85ab2128abdc1b8bc2c0` 的 v2 随机流。启动器在首个 Slurm step 前校验 `configs/faults/v2/SHA256SUMS` 和所选流。每次故障按当前活动物理卡映射同一个选择值，因此不同系统的目标卡号可能不同。

各规模的 t0 均为 20 步无故障训练。从 `chain_summary.json` 读取 `t0.first_batch_sha256` 和 `t0.steps_2_20_s`，供离线对比。主链无需提供 t0 凭据。每步的 `learning_rate` 为该次优化器更新实际使用的值。

每条正式链从 TP1×PP32 开始，每副本 128 个微批。使用本次分配的原生 14B TP1 实测输入，标定和预计算分别计时。组内固定同一分配及节点，两项间隔至少 15 秒。

## 2. 64 卡，8 节点

DP2，GBS256，式 8 的 D 为 2400 秒，学习率衰减 92 步。先跑 t0，随后依次运行 A-11-w64、B-11-w64。

```bash
python3 -B scripts/chain_run.py t0 --world-size 64 --expect-sha FULL_SHA &&
sleep 15 &&
python3 -B scripts/chain_run.py primary --world-size 64 --expect-sha FULL_SHA
```

## 3. 128 卡，16 节点

DP4，GBS512，D 为 1200 秒，学习率衰减 164 步。先跑 t0，随后依次运行 A-11-w128、B-11-w128。

```bash
python3 -B scripts/chain_run.py t0 --world-size 128 --expect-sha FULL_SHA &&
sleep 15 &&
python3 -B scripts/chain_run.py primary --world-size 128 --expect-sha FULL_SHA
```

## 4. 256 卡第一组，32 节点

DP8，GBS1024，D 为 600 秒，学习率衰减 308 步。先跑 t0，随后依次运行 A-11、B-11。

```bash
python3 -B scripts/chain_run.py t0 --world-size 256 --expect-sha FULL_SHA &&
sleep 15 &&
python3 -B scripts/chain_run.py primary --world-size 256 --expect-sha FULL_SHA
```

## 5. 256 卡第二组，32 节点

第二组为 A-22、A-33，按需补跑，可以使用另一次 32 节点分配。

```bash
python3 -B scripts/chain_run.py errorbars --world-size 256 --expect-sha FULL_SHA
```

## 6. 单条运行、续跑和交接

单条运行时同时指定对应规模和链名。恢复整组时沿用原提交、规模和分组，将 `SUITE_DIR` 换成该组之前打印的 `SUITE` 目录。

```bash
python3 -B scripts/chain_run.py --only B-11-w64 --world-size 64 --expect-sha FULL_SHA
python3 -B scripts/chain_run.py primary --world-size 64 --resume SUITE_DIR --expect-sha FULL_SHA
```

每项在 `/public/home/qianyj1/harry/lxh/e2e_runs/chameleon-chain-…/` 下独立建目录，输出 `chain_summary.json`、`measurements/events.jsonl`、`faults.csv`、`report.md`、配置、序列和来源信息。每项结束即生成同名 tar.gz 和 SHA-256，启动脚本自动复核。可在 `SUITE` 目录中单独复核交接文件。

```bash
sha256sum -c *.tar.gz.sha256
```

续跑仅跳过已有成功标记且归档校验通过的项。未完成的链在新目录从头运行，不拼接，不删除原目录。迁移、校准、预热或流水线 P2P 卡住或超时时立即停下并报告，保留 `RUN/logs/` 和原始记录，不继续补跑。
