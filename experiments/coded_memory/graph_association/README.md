# 可编辑知识库的泛化与联想

PBSLM 从带实体标记的文本提出有向三元组。确认后的边可以写入 SQLite 图谱，来源标识随事务保存。联想查询既可以执行指定的关系序列，也可以让给定示例筛选候选序列。系统在同一读快照里执行规则、检测分歧并读取逐边来源。更正和撤销后，新查询会按当前版本重新核验示例与路径。

## 合成世界

训练、阈值选择和最终查询使用独立实体。每个测试世界有两到四跳，文本包含主动、被动和否定表达。关系序列从独立的已确认示例推导。全部 192 道题都使用冻结的留出句式。

| 条件 | 有向边 F1 | 完整证据链 | 已答错误 | 更正、冲突及恢复 |
| --- | ---: | ---: | ---: | ---: |
| 留出句式，训练所见谓词 | 83.02% | 79 / 192 | 0 / 79 | 79 / 79 |
| 留出句式和谓词 | 0.34% | 0 / 192 | 无作答 | — |
| 用 12 个独立世界学习新谓词，再测原谓词 | 68.77% | 68 / 192 | 0 / 68 | 68 / 68 |
| 同一适配权重，测试新谓词 | 60.15% | 44 / 192 | 0 / 44 | 44 / 44 |

原配置的阈值用原谓词验证集选为 0.95。新谓词适配用 53 个有向样本，验证同时包含旧谓词和新谓词，选出的阈值为 0.50。报告同时提供旧模型在 0.50 下的边抽取对照。每条计为成功的链都逐边核对谓词、方向和原文句号索引。确认的事务替换最终目标后，系统按新证据回答，添加竞争目标时拒答，两个事务都撤销后恢复原证据。样本规模和合成语法限制了可推断的错误率。[原始留出](synthetic-report.json) · [少样本结果](synthetic-adapt-report.json) · [冻结样本和逐题输出](synthetic-heldout.json.gz) · [适配逐题输出](synthetic-adapt-heldout.json.gz)

固定相同阈值 0.50 后，未适配权重在旧谓词与新谓词组分别给出 178 和 24 条完整证据链。少样本适配后分别为 68 和 44，四项已答错误均为零。加入 24 个旧谓词世界参与训练后，完整证据链分别为 94 和 65，新谓词组另有一次误答。固定阈值的对照测到了新谓词收益以及旧谓词覆盖下降。[固定阈值对照](synthetic-matched-threshold.json) · [加入旧样本的结果](synthetic-replay-report.json)

## 真实文档

Re-DocRED 按文档划分。用 600 篇训练拟合，250 篇开发文档选阈值，500 篇原测试文档做留出评测。训练和留出移除重复标题及相同全文。16 种关系按拟合文档的频次确定。模型接收句子与候选实体的跨度和类型。数据原本提供文档级边和支持句编号。预测边对应两实体同句出现的候选，每种有向关系保留分数最高的句子。

| 条件 | 有向边 F1 | 完整证据链 / 179 道可达题 | 作答 / 358 道题 | 已答错误 |
| --- | ---: | ---: | ---: | ---: |
| 实体类型、顺序和距离 | 23.18% | 5 / 179 | 20 / 358 | 15 / 20 |
| 哈希词组上下文 | 22.68% | 4 / 179 | 15 / 358 | 10 / 15 |
| 冻结 BGE 加方向分类头 | 33.31% | 11 / 179 | 22 / 358 | 8 / 22 |

可达题使用两个或三个相接的标注关系，至少涉及两句标注证据。每篇入选文档还有一条按标注缺少路径的配对对照。上表的链式测试提供关系序列。阈值从 0.20 抬到 0.50 时，上下文模型的留出作答由 22 次变为 18 次，错误由 8 次变为 3 次。0.90 时全部拒答。真实题和配对对照分别报告风险上界，未得到可用的低风险覆盖。语料的缺边标签代表未标注链，实际世界仍可能有其他支持。该成绩的范围是提供候选实体和路径的文档推理。Natural Questions、TriviaQA 继续按独立协议验收。[Re-DocRED 论文](https://aclanthology.org/2022.emnlp-main.580/) · [公开数据版本](https://github.com/tonytan48/Re-DocRED/tree/ccfb54f5ddf5836027c87badda10f6dfc56efaac/data) · [独立开放问答协议](../OPEN_QA_PROTOCOL.md)

另一项真实文档对照向运行时提供一个独立开发文档的已核验起点与终点。系统从 272 种一跳和两跳规则中选出与示例一致的组合，应用到测试文档中的新实体。173 篇具备两跳任务的测试文档中，138 篇的规则有对应示例。写入已核验边时，这 138 道联想题全部答对，128 道提供整条人工标注证据。128 条证据链逐条通过更正、冲突拒答和撤销恢复。写入模型提出的边时，答对 15 道、答错 3 道，其中 12 道提供完整标注证据。测试用文档与示例文档隔离，任务只覆盖在开发文档中找到示例的组合。[跨文档迁移与更正](document-transfer.json) · [逐题证据与事务版本](document-transfer-traces.json.gz)

33,360,000 参数的 BGE 加 201,488 参数分类头，总计 33,561,488 参数。模型文件约 134.5 MB，测试用预测关系库约 0.50 MB。包含训练、评估和模型载入的进程峰值 RSS 约 1.28 GB，峰值 CUDA 分配约 304 MB。图谱预测链的中位查询约 0.30 ms，独立于文本编码耗时。[真实对照](document-baseline.json) · [上下文对照](document-contextual.json) · [阈值曲线](document-risk.json) · [划分索引](document-partitions.json)

## 运行

可用 `python -m runtime.mutable_graph_cli --database /tmp/pbslm-graph.sqlite` 开启 JSONL 接口。给命令增加 `--relation-checkpoint experiments/coded_memory/graph_association/document-context.pt` 可载入纯词组方案。上下文版本使用 `--relation-checkpoint experiments/coded_memory/graph_association/document-contextual.pt --relation-encoder /path/to/bge-small-en-v1.5`。[编码器固定版本](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a)

```jsonl
{"operation":"propose_relations","tokens":["The","office","appointed","River","."],"mentions":[{"entity":1,"start":1,"end":2,"kind":"ORG"},{"entity":2,"start":3,"end":4,"kind":"PER"}]}
{"operation":"apply","token":"verified-example","edits":[{"subject":1,"relation":8,"target":2,"source":"note-1","present":true},{"subject":2,"relation":9,"target":3,"source":"note-2","present":true}]}
{"operation":"apply","token":"verified-new","edits":[{"subject":4,"relation":8,"target":5,"source":"note-3","present":true},{"subject":5,"relation":9,"target":6,"source":"note-4","present":true}]}
{"operation":"associate","start":4,"alphabet":[8,9],"maximum_length":2,"examples":[{"start":1,"targets":[3]}],"functional_relations":[8,9]}
{"operation":"revoke","token":"undo-new","target":"verified-new"}
{"operation":"associate","start":4,"alphabet":[8,9],"maximum_length":2,"examples":[{"start":1,"targets":[3]}],"functional_relations":[8,9]}
```

关系候选由应用确认后，通过 `apply` 写入。文本输入可传分词数组，也可传字符串，实体跨度使用零起始、右端不含的 token 坐标。联想返回 `answered`、`insufficient_evidence`、`conflict`、`inconsistent_examples` 或 `budget_exhausted`。调用方可通过 `programs` 给定更长的路径或递推规则。若声明某关系在每一步只有一个有效目标，使用 `functional_relations` 检测中途的竞争记录。

真实文档复现使用 `python -m evaluation.graph_relation_documents`、`python -m evaluation.graph_relation_contextual`、`python -m evaluation.graph_association_risk` 和 `python -m evaluation.graph_association_transfer`。将原仓库中的 `train_revised.json`、`dev_revised.json`、`test_revised.json` 依次保存为 `train.json`、`dev.json`、`test.json`。运行 `--help` 查看各入口所需路径。合成复现使用 `python -m evaluation.graph_association_synthetic --encoder /path/to/bge-small-en-v1.5 --output /tmp/pbs-association`。给新运行添加 `--adapt-checkpoint /tmp/pbs-association/synthetic.pt` 复测少样本适配。
