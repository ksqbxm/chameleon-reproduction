# Chameleon 8B 独立评测合同

来源为 SOFT `fa70f2121fca946d99a55fdbb85ef320b0060de8` 的 Git 对象。三份规格由
`experiments/e2e_eval/config.py` 的 atomic256 生成器一次性提取，JSON Schema 取自同提交的
`contracts/v4`。规格增加来源字段，输出位置替换为 `{run_dir}` 后重算 config_id，保留原 workload_id。
清单相对本目录解析。规格中的参考模型 TP/PP 和分层仅用于标识 SOFT。Chameleon 只读取工作负载，
使用自身的连续切分器。正式环境不依赖 SOFT 检出目录。变更须由负责人通知后手动同步并更新项目进度。

## 训练配置核对

核对依据为该提交的 train_argv、entrypoint、Megatron 的 training.py、arguments.py 和优化器默认值，
以及本仓库的 QwenStage、MasterAdam、样本缓存读取器和评测入口。

| 项目 | SOFT | Chameleon |
|---|---|---|
| 层数、隐藏维、FFN、词表 | 36、4096、12288、152064 | 相同 |
| 查询头、分组、头维 | 32、8、128 | 相同 |
| 位置、注意力 | RoPE 1000000、GQA、FP32 softmax、QK norm | 相同 |
| 激活、归一化 | SwiGLU、RMSNorm 1e-5 | 相同 |
| bias、嵌入与输出共享、重算 | 全部关闭 | 相同 |
| 精度 | BF16，主权重、梯度累积及两阶矩 FP32 | 相同 |
| 序列、MBS、数据划分 | 2048、1、98/1/1 | 相同 |
| 数据、tokenizer、训练种子、故障种子 | Alpaca、Qwen3-8B、1234、1234 | 共享样本及来源摘要，种子相同 |
| 位置和注意力重置、EOD mask、按 token 计损失 | 全部关闭 | 相同 |
| attention / hidden dropout | 0.1 / 0.1 | 相同 |
| 初始化 | σ=0.02，输出投影除以 √72 | 相同，按模块确定性初始化 |
| 优化器、β、epsilon、裁剪 | 解耦 Adam、0.9/0.999、1e-8、1 | AdamW，参数相同 |
| LR | 1e-5 到 1e-6，cosine，18 次更新，预热 0 | 按已提交步数计算相同余弦进度 |
| WD | constant 0.01，一维归一化参数含 QK 为 0 | 相同 |
| 初始 TP × PP，微批数 | 4 × 4，16 | 1 × 8，8 |
| 32 / 64 卡 DP 和 GBS | DP 2 / 4，GBS 32 / 64 | DP 4 / 8，GBS 32 / 64 |
| 故障 | 提交第 2 步后物理 rank 13 | 相同，第 3 步为恢复提交 |
| 投影 checkpoint 间隔 | 20 步 | 相同，仅用于投影 |

| 场景 | 更新次数 | LR 样本数 | WD 样本数 | 稳态提交 |
|---|---:|---:|---:|---|
| 32g no_fault | 5 | 576 | 160 | 3–5 |
| 32g single_gpu | 7 | 576 | 224 | 5–7 |
| 64g single_gpu | 7 | 1152 | 448 | 5–7 |

LR 和数据覆盖长度为 18 × GBS，WD 区间为训练更新次数 × GBS，单位为样本。初始 PP8 的
Transformer 层数为 2/3/4/4/5/6/7/5，首段另含 embedding，尾段另含 final_norm 和 lm_head。
恢复可采用异构 PP。配置对齐不代表不同运行时产生逐位相同的数值。
