# 可写记忆与共享预测分布

本轮测量可学习的写入与读取能否带来小模型的持续收益。考虑顺序符号 $x_t$，递归状态为 $h_t$。读头对之前的 $h_j$ 学习检索分数，记录已经观测的 $x_j$，并把找到的符号概率加到直接预测上。

$$p(x_t=v)=(1-g_t)p_\theta(v\mid h_t)+g_t\sum_{j<t}\alpha_{tj}\mathbf{1}[x_j=v].$$

编码器和解码器在同一时刻只写入已经读过的符号。两者从相同参数和空记忆开始。算术流随档保存模型和原始数据的 SHA-256。单独用前缀自由生成时，写入的后续符号来自模型自己的输出。共享参数和历史缓存的开销单独计量。[指针混合模型](https://arxiv.org/abs/1609.07843) · [预测和压缩](https://arxiv.org/abs/2309.10668)

| 对照 | 验证内容 |
| --- | --- |
| 上轮六族冻结数据 | 同一批记录的 bits/value、逐值重建和后四分之三的自由生成 |
| 参数规模相近的普通 GRU | 写入与读取对编码和生成的贡献 |
| 扩大的 Wikipedia 文本数据 | 按文章隔离，从 10% Wiki 本机样本提取。计入读头权重后比较 zlib 9 |
| 开放问答 | 受旧实验协议约束，单独观察证据更新和拒答条件 |

主训练固定 21,600 个有效秒。阶段检查点用于方法诊断，最佳检查点依据预留验证集的码长选择。报告区分实际归档大小和带权重的全成本，以及可精确重建的序列与自由生成的序列。运行时留出磁盘并只保留最近和验证最佳的训练检查点。

## 留出结果

在上轮固定的六族 393,216 个符号上，73,474 参数的因果记忆模型的实际编码为 1.468 bits/value，计权重为 3.085。76,125 参数的普通 GRU 分别为 1.775 和 3.376。zlib 为 1.727。因果记忆模型完整续写 2,519 / 6,144 条，普通 GRU 完整续写 1,321 条。完整续写来自合成族。两组均通过独立进程的逐值无损解码。[因果记忆对照](early-memory-v2-report.json) · [普通 GRU 对照](plain-bench-report.json)

再给两种模型各 16,000 步训练预算，使用验证结果选检查点。两个种子下，因果记忆模型的实际码长为 1.468 和 1.481 bits/value，普通 GRU 为 1.799 和 1.795。完整续写分别为 2,519 对 1,251 条和 2,469 对 1,227 条，两个种子的 Wikipedia 整条续写均为零。第二个种子的因果记忆模型选中第 14,000 步。两组仍使用第一个实验的六族留出。[种子 413927 的 GRU](matched-plain-413927-report.json) · [种子 627361 的因果记忆](matched-memory-627361-report.json) · [种子 627361 的 GRU](matched-plain-627361-report.json)

Wikipedia 复测使用从 1,051 篇从未用于该试验训练或先前测试的文章抽取的 16,384 条 64 字节片段。验证集选出的 64,000 步检查点用 6 位权重打包，独立进程重新解码全部 2,097,152 个半字节。完整体积 371,281 字节，包含 64,349 字节权重。相同内容打包后 zlib 9 为 449,338 字节，XZ 6 为 371,944 字节。6 位方案在这批数据上较 zlib 小 17.4%，较 XZ 小 0.18%。同一检查点的 8 位权重方案为 383,950 字节。6 位方案完整自由续写为 0 / 16,384。码长与保真重建的结论限于本次可恢复的存档。[6 位结果](wiki-replication-6bit-report.json) · [独立解码](wiki-replication-6bit-independent-audit.json) · [数据清单](wiki-replication-manifest.json)

第二批互斥文章复测使用同一检查点和 6 位打包，权重与编码合计 372,616 字节，较 XZ 的 373,496 字节少 880 字节，逐值解码全部通过。第一批复测的同规模 6 位普通 GRU 达到 369,766 字节，比可写记忆模型小 1,515 字节。两个对照支持学习概率分布在该规模可摊薄模型成本，可写记忆在真实文本上的贡献仍需单独验证。[第二批 Wiki 复测](wiki-second-replication-6bit-report.json) · [普通 GRU 复测](wiki-replication-plain-6bit-report.json)

同一检查点评估 266 篇额外文章的 4,096 个 256 字节片段，全部逐值还原。全成本 362,476 字节，低于 zlib 的 407,421 字节，高于 XZ 的 335,484 字节。与 64 字节片段相比，XZ 在较长、同样总量的数据上获得了更大的压缩增益。[较长文本](wiki-long-context-6bit-report.json) · [独立解码](wiki-long-context-6bit-independent-audit.json)

在另一个互斥文章组按顺序取 1,024、2,048、4,096 个 256 字节片段，模型载荷分别为 1.149、1.137、1.146 bits/value。由于权重只写入一次，全成本随数据量增长降至 2.131、1.628、1.391。同组 XZ 降至 1.398、1.337、1.294。模型到 4,096 条时超过 zlib 的压缩率，XZ 仍占优。每个规模均通过独立解码。[1,024 条](wiki-volume-1024-report.json) · [2,048 条](wiki-volume-2048-report.json) · [4,096 条](wiki-volume-4096-report.json)

从训练阶段模拟 4 位矩阵量化的 64 宽度模型，在原 8,192 条文章独立留出上计入权重后为 1.530 bits/value，zlib 为 1.715，XZ 为 1.468。全部 1,048,576 个半字节逐值复核。对同组样本，把 85 宽度普通 GRU 训练后直接量化到 4 位的成本为 1.655 bits/value。这个对照同时改变了训练方式与宽度。[4 位训练及复核](wiki-qat-bench-report.json) · [普通 GRU](wiki-plain-bench-report.json)

### 六小时检查点对照

主训练完成 21,600.0003 秒和 2,219,054 步。验证集平均码长最低的是第 16,000 步。两个检查点均在同一批 393,216 个半字节上通过独立解码。表中的续写测试只公开前 16 个符号，后 48 个由模型自行生成。[训练回执](memory-training.json) · [最佳检查点审计](final-memory-independent-audit.json) · [末步检查点审计](final-memory-last-independent-audit.json)

| 检查点 | 实际 bits/value | 含权重 bits/value | 完整续写 |
| --- | ---: | ---: | ---: |
| 验证集选定 | 1.4676 | 3.0893 | 2,519 / 6,144 |
| 六小时末步 | 1.4889 | 3.1043 | 2,616 / 6,144 |
| zlib 9 | 1.7269 | 1.7269 | — |
| XZ 6 | 1.6873 | 1.6873 | — |

末步多完整续写 97 条，码长略增。两个检查点在 Wikipedia 家族的完整续写均为零。另一个长窗口训练分支，在两批独立的 256 字节文本上计入权重后分别为 1.3624 和 1.3712 bits/value，同组 XZ 分别为 1.2798 和 1.2938。[最佳检查点](final-memory-report.json) · [末步检查点](final-memory-last-report.json) · [长文本验证](wiki-long-trained-bench-report.json) · [长文本复测](wiki-long-trained-wide-report.json)

## 开放问答检索

固定 600,379 个 Wikipedia 段落及两个基准的官方留出。BGE-small-en-v1.5 的查询与文本向量定义原始分数。码本只使用索引向量拟合。单级和两级乘积量化的每段码长分别为 24 和 48 字节。4 位标量量化使用同一旋转和每维尺度。命中统计表示前十段至少有一段包含答案别名。[BGE 模型](https://huggingface.co/BAAI/bge-small-en-v1.5)

| 向量索引 | 索引字节（含段落 ID） | NQ 命中 | TriviaQA 命中 |
| --- | ---: | ---: | ---: |
| FP16 | 465,894,360 | 1,953 / 3,610 | 5,493 / 11,310 |
| 单级乘积量化 | 19,704,160 | 1,675 / 3,610 | 4,512 / 11,310 |
| 两级乘积量化 | 34,309,992 | 1,859 / 3,610 | 5,093 / 11,310 |
| 4 位标量量化 | 120,371,992 | 1,849 / 3,610 | 5,368 / 11,310 |

两级码本用原索引的 7.36% 空间保留 95.19% 的 NQ 命中数和 92.72% 的 TriviaQA 命中数。NQ 检索含查询编码时峰值有效 CUDA 分配从 557.9 MB 降至 222.5 MB。完整数据库和接下来的答案抽取另计。[NQ 复核](pq-residual-nq_open.json) · [TriviaQA 复核](pq-residual-trivia_qa.json)

同一两级码本可用查询对各质心的内积表直接评分。测试在 Tesla T4 上进行，查询向量预先计算，批大小为 64。NQ 和 TriviaQA 的前十段平均重合率分别为 99.12% 和 99.09%。中位批耗时分别从 158.9 降至 83.6 ms、从 158.9 降至 84.6 ms。NQ 检索阶段的峰值 CUDA 分配从 157.5 MB 降至 68.7 MB。两种路径的浮点舍入不同。数字只涵盖检索阶段，GPU 上同时有训练任务。[NQ 直接查表](direct-nq_open.json) · [TriviaQA 直接查表](direct-trivia_qa.json)

码本训练也可直接考虑查询打分。测量拟合查询的二阶矩 $M=E[qq^T]$，则段落向量误差 $e$ 带来的平均平方打分误差为 $e^TMe$。编译时用正则化后的矩阵平方根变换段落，查询用其逆变换，因此未量化时保留原内积。用同样的两级码长和多一张变换矩阵，体积 34.61 MB。NQ 前十段命中由 1,859 增至 1,867，TriviaQA 由 5,093 增至 5,137。第一个段落的命中分别增加 58 与 58 道。[查询矩阵拟合](query-metric.json) · [NQ 结果](query-metric-nq_open.json) · [TriviaQA 结果](query-metric-trivia_qa.json)

在同一索引上直接查表得到候选，再从数据库读取前 64 段，按原编码器重算向量后重排。前十段命中为 NQ 1,940 / 3,610、TriviaQA 5,436 / 11,310，达到完整 FP16 索引命中数的 99.33% 和 98.96%。只重算前 20 段时命中 1,911 和 5,333。该方案增加查询时的段落编码计算，两个官方留出在同时运行训练任务的 T4 上共耗时约 27 分钟。[NQ 重排](shortlist-nq_open.json) · [TriviaQA 重排](shortlist-trivia_qa.json)

直接用语义索引提供段落地址时，可以省略 SQLite 的词法检索表，并按每页八段合并证据存储。分页正文 278,102,016 字节，连同查询感知索引合计 312,707,048 字节，比单独的原词法知识库小 52.6%。转换复核了全部 600,379 段正文。两个问答留出的 298,400 次前二十段查找也逐项返回完全相同的 ID、分数、标题、来源与正文。以每批耗时除以该批问题数计，正文读取中位耗时从 0.38 ms 增至 0.80 至 0.85 ms。这个布局适用于语义检索，端到端混合检索的对照仍使用原词法知识库。[分页转换](paged-payload-conversion.json) · [NQ 正文复核](paged-payload-nq_open.json) · [TriviaQA 正文复核](paged-payload-trivia_qa.json)

用文章摘要的哈希划分三个可见版本，回放逐批加入的知识。在 NQ 中，新增两批文章使前十段命中从 1,725 变为 1,827 再到 1,859。TriviaQA 从 4,757 变为 5,008 再到 5,093。新段落也挤出了少数旧命中。撤回最后一批后，所有问题逐个恢复撤回目标版本的检索地址。此试验使用预先构建的整个索引及固定码本模拟逐批可见性。[NQ 回放](growth-nq_open.json) · [TriviaQA 回放](growth-trivia_qa.json)

独立的写入实验只用最初的 418,425 段学习码本。随后直接从正文编码 121,056 段和 60,898 段，逐批写入 SQLite。每次撤回都逐字节恢复此前活跃的代码，重新打开数据库也能读回预期段落。两批写入后，前十段命中数在 NQ 从 1,716 增至 1,850，在 TriviaQA 从 4,739 增至 5,102。两组分别有 72 和 297 次阶段性失去旧命中，说明添加证据后仍需控制候选竞争。[写入回执](online-writes.json) · [NQ 检索](online-nq_open.json) · [TriviaQA 检索](online-trivia_qa.json)

固定完整向量索引时，用拟合问句和证据段落的别名命中监督训练 36,912 参数的低秩查询适配器。TriviaQA 的前十段命中由 5,493 增至 5,782，NQ 由 1,953 变为 1,951。这个结果衡量检索，本文中完整问答有独立指标。[NQ 查询适配](query-nq_open.json) · [TriviaQA 查询适配](query-trivia_qa.json)

## 端到端问答

所有配置使用同一个 Wikipedia 样本和冻结的问句划分。下表统计候选重排后的精确匹配。拒答规则从校准集的拟合折学习，用独立认证折校验。蒸馏查询编码器使用剔除冻结问句后的训练数据，复用原查询向量空间。

| 配置 | 参数 | NQ 精确匹配 | TriviaQA 精确匹配 | 峰值 CUDA 分配 |
| --- | ---: | ---: | ---: | ---: |
| 原向量及适配 MiniLM | 66,573,208 | 728 / 3,610（20.17%） | 3,048 / 11,310（26.95%） | 687.7 MB |
| 两级码本、查询适配及适配 MiniLM | 66,610,120 | 697 / 3,610（19.31%） | 3,014 / 11,310（26.65%） | 288.9 MB |
| 三层蒸馏查询编码器、两级码本及公开阅读器 | 98,919,448 | 607 / 3,610（16.81%） | 2,697 / 11,310（23.85%） | 469.9 MB |

六项认证覆盖率均为 0%。原向量配置的候选里有正确答案的题目分别为 1,518 和 5,161，重排分别选对 728 和 3,048。两级码本配置相对原向量配置少答对 31 和 34 道，峰值张量分配减少 58.0%。语料和词法索引仍占 659.1 MB，独立向量索引占 34.31 MB。[原向量 NQ](ranked-nq_open.json) · [原向量 TriviaQA](ranked-trivia_qa.json) · [两级码本 NQ](compact-nq_open.json) · [两级码本 TriviaQA](compact-trivia_qa.json) · [蒸馏 NQ](distilled-nq_open.json) · [蒸馏 TriviaQA](distilled-trivia_qa.json)

## 在线键检索控制

生成记录包含写入、改写、撤销、别名和近似未知项。训练用可微二值化学习 18 位和 24 位键。24 位方案在 16,384 个留出问题中返回 11,339 次，答对 7,276 次。两种长度均无经校准满足 1% 上限的置信阈值。遵从该合成数据已知的一字符改写规则的全键匹配答对 10,901 次且无误答。[18 位报告](episodic-18.json) · [24 位报告](episodic-24.json)

## 复现六族压缩实验

从仓库根目录运行。训练语料使用与上一轮相同的采样脚本和知识文件。将 `wiki_sample` 指向 10% Wikipedia 样本，按上一轮的清单核对生成文件的身份。训练器按有效训练时间运行，定期覆盖最近检查点并另存验证码长最低的检查点。[知识文件清单](../open_qa_paged/wiki-tenth.json) · [六族数据清单](../learned_storage/data-manifest.json)

```sh
run_dir=/path/to/adaptive-memory-run
wiki_sample=/path/to/knowledge.sqlite3
python -m evaluation.learned_storage_data --knowledge "$wiki_sample" --output "$run_dir/data.npz"
python -m training.train_adaptive_memory_codec --data "$run_dir/data.npz" --output "$run_dir/memory" --seconds 21600
for checkpoint in best latest; do
  python -m evaluation.adaptive_memory_codec_study --data "$run_dir/data.npz" \
    --checkpoint "$run_dir/memory/$checkpoint.pt" --output "$run_dir/$checkpoint"
  python -m evaluation.adaptive_memory_codec_study --data "$run_dir/data.npz" \
    --output "$run_dir/$checkpoint" --audit
done
```

CPU 编解码分别在单独的进程中执行，并核对所使用的权重和解出的数据哈希。实验验证本机软件栈的独立进程往返。量化后的参数推理包含浮点计算，跨平台码流兼容性有待实测。[编解码代码](../../../evaluation/adaptive_memory_codec_study.py)
