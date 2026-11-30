# 开放问答知识正文共享分页

将同一文章相邻窗口中逐字节相等的公共词序列合并。每页最多 8 个窗口，用字节偏移恢复原始段落。保留相同 FTS5 表和行号，读取时仅解压命中的页。

| 指标 | 逐段压缩 | 共享分页 |
| --- | ---: | ---: |
| SQLite 完整字节数 | 296,591,360 | 276,705,280 |
| 10,000 次随机读取中位数 | 0.0172 ms | 0.0395 ms |
| 10,000 次随机读取第 95 百分位 | 0.0183 ms | 0.0429 ms |

完整文件缩小 6.70%。逐字节核对全部 274,653 个段落。公开阅读器照常运行两个预留开发集，768 个问题的逐题预测、引用段落、置信度和证据一致性全部相同。两轮指标均为 NQ 17/226、TriviaQA 33/237。随机读数包含本机 SQLite 查询和解压，使用已核对全文后的缓存状态。

相同检索下，17.65M PBSLM 原生候选答对 NQ 3/226、TriviaQA 0/237。问题注意力版分别为 3/226、4/237。用训练分区适配后，分别为 9/226、1/237。各候选均低于阶段目标，拒答校准均为零覆盖。这些分数测量约 0.30 GB 知识前缀上的开发性能，完整冻结留出独立运行。DPR 在另一个较大 Wikipedia 语料和检索设置中测得更高的金答案段落覆盖率，可作为检索研究的外部参考。

[汇总、哈希与分区审计](report.json) · [转换代码](../../../scripts/data/pack_open_qa_passages.py) · [DPR 论文](https://aclanthology.org/2020.emnlp-main.550/)

## 完整语料复测

知识库从 6,444,478,464 字节缩至 6,066,294,784 字节，节约 5.87%。逐项复核 6,003,795 条段落的 ID、文档归属和原始文字。以种子 363611 从两组开发题中各抽取 32 道，前十段的 ID、BM25 分数、元数据和全文逐项相同。1 万次随机段落读取的中位时延从 0.019 ms 增至 0.042 ms。标题和 FTS 倒排表继续使用 SQLite。复测将压缩副本放在内存文件系统，时延只描述这次环境。

复现压缩使用 `python -m scripts.data.pack_open_qa_passages --source knowledge.sqlite3 --output knowledge-paged.sqlite3 --page-windows 8 --random-reads 10000`。输入的哈希与两个正式留出报告一致。[完整段落复核](full-corpus.json) · [检索一致性记录](full-corpus-retrieval-audit.json)

## 本机 10% 样本

按训练文本来源分层，以固定种子和文章哈希排序，保留 20,150 篇文章中的 600,379 个段落。每个来源保留完整文章直到达到段落配额，边界处保留最后一篇的前几个窗口。SQLite 文件为 659,103,744 字节。全部保留段落均按原 ID、所属文章和正文逐字节复核，FTS5 完整性及本地检索已实测。正式留出成绩对应此前的完整索引。将来使用小索引评测时，使用与样本哈希绑定的检索缓存。

```sh
python -m scripts.data.sample_open_qa_knowledge \
  --source knowledge.sqlite3 --output knowledge-wiki-tenth.sqlite3
```

重新获取源语料时，NQ 可通过已固定版本的 HTTP 字节范围逐段读取，TriviaQA 构建脚本逐个校验训练分片并在使用后释放临时分片。[样本清单](wiki-tenth.json) · [抽样代码](../../../scripts/data/sample_open_qa_knowledge.py) · [NQ 流式读取](../../../scripts/data/prepare_open_qa_knowledge.py) · [TriviaQA 分片读取](../../../scripts/data/append_trivia_knowledge.py)
