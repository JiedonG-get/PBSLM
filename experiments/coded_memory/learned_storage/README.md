# PBSLM 的六种可学习存储原型

2026-11-29 停止了布尔多项式和静态位图方向的扩展。以下对照测量学出来的表示和概率分布能压缩多少，以及它们在同族新样本上能延续多少结构。两次训练随机种子使用同一批数据。[旧方向归档](../abstract_reader/BINARY_MEMORY.md)

## 统一数据与口径

- 每条有 64 个取值为 0 至 15 的符号。训练 24,576 条，验证 3,072 条，测试 6,144 条。六族分别是循环、反射、重复停留、含随机更改的结构数据、独立均匀随机数据和 Wikipedia 文本的 UTF-8 半字节。各折之间排除了整条重复样本，Wikipedia 还按文章划分。正式留出来自 28 篇文章的 1,024 个短片段。[数据清单](data-manifest.json) · [公开生成数据](synthetic.npz) · [生成代码](../../../evaluation/learned_storage_data.py)
- `bits/value` 以实际落盘的算术编码文件计算，包括头、校验和、VQ 码字或必要的前缀。第二种口径把一次共享的 FP16 权重包和检索银行计入分子。每个方法的 393,216 个测试符号都由一个独立进程重新读取权重和压缩文件后逐值校验。[训练与读取代码](../../../models/learned_storage.py) · [算术编码](../../../models/storage_range_codec.py) · [独立复核](independent-audit.json)
- 生成测试只给测试记录的前 16 个真实符号。模型自由生成后续 48 个符号，逐位正确率和 48 个全对的记录数都单独统计。测试时更新只取这 16 个已观测符号，对每条记录做三次末层快权重更新。其他方向在测试记录上保持参数固定。

## 首次训练结果

| 方法 | 实际 bits/value | 含权重 bits/value | 已存值逐值重建 | 新样本逐值正确率 | 新样本整段全对 |
| --- | ---: | ---: | --- | ---: | ---: |
| 梯度训练 VQ 码本 | 4.335 | 7.398 | 393,216 / 393,216 | 15.13% | 0 / 6,144 |
| 神经引导程序提案 | 2.848 | 5.803 | 393,216 / 393,216 | 54.25% | 1,922 / 6,144 |
| 超网络生成权重 | 2.934 | 6.189 | 393,216 / 393,216 | 41.39% | 60 / 6,144 |
| 可训练检索索引 | 6.071 | 7.579 | 393,216 / 393,216 | 21.44% | 0 / 6,144 |
| 测试时快权重更新 | 2.919 | 3.722 | 393,216 / 393,216 | 25.14% | 61 / 6,144 |
| 小型自回归压缩器 | 2.567 | 3.370 | 393,216 / 393,216 | 25.00% | 41 / 6,144 |

原始半字节为 4.000 bits/value。zlib 逐族压缩平均 1.727 bits/value，在这批数据上比六个学习原型都小。所有原型都借助真实符号的算术编码流完成无损重建。VQ 单用码字时整段精确恢复为零，在 Wikipedia 家族的 64 个可用码中实际使用了 9 个。程序模型用生成训练样本的程序标签学习提案，每题执行最高分的三个候选并用前缀一致性筛选。该实现验证有限操作集合中的学习排序。简单最短前缀周期控制共生成对 1,494 条，在纯循环家族答对 619 条，高于程序模型的 485 条。程序模型在反射和重复停留家族分别答对 518 与 917 条，高于该控制的 304 与 571 条。[逐族结果](report.json) · [生成控制](independent-audit.json)

## 第二个种子与迁移范围

第二个种子再次以自回归取得最小编码 2.595 bits/value，加权重 3.400。程序提案以 53.34% 保持最高自由续写逐值正确率，共完整生成 1,872 条。共享自回归权重的测试时更新在两个种子均增加实际编码开销，逐值生成相对原模型分别变化 +0.14 与 −0.60 个百分点。测试时适配的收益随数据族变化。[第二种子结果](report-seed-236567.json) · [第二种子独立复核](independent-audit-seed-236567.json)

Wikipedia 上自回归的实际编码为 1.913 和 1.876 bits/value，zlib 为 1.875。六种方法在两个种子的 Wikipedia 留出上都没有整段全对，独立均匀控制的逐位生成接近 6.25%。这批任务测量数值和文本短片段的压缩与续写，PBSLM 的开放问答验收仍需在 Natural Questions 和 TriviaQA 上独立完成。

## 复现

从仓库顶层运行以下命令复现公开合成部分。完整结果使用本地 10% Wikipedia 索引生成两套输入数据。[Wiki 样本清单](../open_qa_paged/wiki-tenth.json)

```sh
study=experiments/coded_memory/learned_storage
python -m training.train_learned_storage --data "$study/synthetic.npz" --output /tmp/pbs-learned-weights --device cuda
python -m evaluation.learned_storage_study --data "$study/synthetic.npz" --manifest "$study/data-manifest.json" \
  --weights /tmp/pbs-learned-weights --output /tmp/pbs-learned-archives
python -m evaluation.audit_learned_storage --data "$study/synthetic.npz" --weights /tmp/pbs-learned-weights \
  --archive /tmp/pbs-learned-archives --output /tmp/pbs-learned-audit.json
```

用 `python -m evaluation.learned_storage_data --knowledge PATH --output /tmp/pbs-learned-data/data.npz` 得到完整输入。把上面的数据路径换成新生成的 `data.npz`，并使用同目录的 `data.json`。训练的两个种子为 236549 和 236567，每个训练 1,200 步。两个种子的检索银行都来自相应的训练折。算术编解码使用单线程 CPU 和冻结权重，完整值流由 SHA-256 校验。[VQ-VAE](https://arxiv.org/abs/1711.00937) · [DreamCoder](https://arxiv.org/abs/2006.08381) · [HyperNetworks](https://arxiv.org/abs/1609.09106) · [DPR](https://arxiv.org/abs/2004.04906) · [TTT](https://arxiv.org/abs/2407.04620) · [Language Modeling Is Compression](https://arxiv.org/abs/2309.10668)
