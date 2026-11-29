# 可扩展的无损关系记忆

本轮研究从 2026-11-29 13:40:35 UTC 开始。连续研究窗口最早在 2026-11-30 01:40:35 UTC 满 12 小时。代码、对照协议、可公开的输入和聚合结果提交到 `research/coded-memory`。

[研究窗口进度](campaign.json) · [长跑计数](endurance-progress.json) · [共享证据独立长跑](endurance-shared-progress.json) · [单库历史长跑](endurance-single-store-progress.json) · [目标分块长跑](endurance-target-blocks-progress.json)

## 研究来路

- PBSLM 的长期目标包括持续输入与输出、可撤销在线记忆和小于 100M 参数的真实开放问答。开放问答另有冻结验收口径，两组各至少 30% 精确匹配，至少 20% 认证覆盖，已答错误率的单侧 95% 上界至多 1%。阅读器的检索、抽取和重排对照尚未通过这项验收。[开放问答协议](../OPEN_QA_PROTOCOL.md) · [证据对照](../evidence_sets/README.md)
- 六种学习型压缩实验分别测了落盘码长、精确还原和对同族新样本的自由生成。后续因果记忆改进了合成测试族的码长与续写，真实 Wikipedia 片段的整段续写仍为零。本文把可复用的关系路径和必须保留的具体事实都计入存储成本。[六种原型](../learned_storage/README.md) · [可写记忆与压缩](../adaptive_memory/README.md)
- 日程更正在预设语法内通过 1,440 项留出判断。随后递推验证中，给定关系类型可正确确认 24 条终点并写回，两种用小模型选择证据的办法均为 0 / 24。本轮把这些可执行的关系抽象扩展到更大的可写库，并继续检验学习式关联。[日程更正](../schedule_correction/README.md) · [递推联想](../memory_association_probe/README.md)

## 实现与核验协议

- 保留既有 Wikidata 编码中的实体 ID。新的文本键分配持久 ID，重开与撤销关系后仍可用同一个 ID。
- 底图使用既有的无损对象分页。独立存储层按起始实体范围保存压缩增量。修改以事务原子发布，读事务在同一版本读取底图与增量。只重新编码受影响的分片。
- 关系记录保留来源与当前版本。重放同一事务应得到相同回执，撤销可恢复之前的来源记录。基准分别报告文件字节数、逻辑字节数、修改页数、延迟分位数与内存使用。实验中的撤销保留历史记录。
- 固定关系路径是一组稀疏邻接表的连续组合。可递推的关系用有界遍历执行。写回的结论记录读过的邻接行。相关行变化后重新计算，从而处理另一路径、缺失补齐与旧路径被删除的情形。
- 只变更来源且关系边仍有效时，已缓存的逐边证据可继续复用。快照单独读取当前来源。撤掉最后一个来源后，该边及依赖查询立即失效。当前实现再次通过完整底库的恢复与更正对照。[复测报告](full-graph-current-report.json)
- 以独立集合模型对照生长、重复提交、撤销、重开及推导更新。使用现有全量 Wikidata 分页库复测读出和局部修改。在合成留出上单独测所学关联选择的适用范围。

技术参照包括稀疏布尔矩阵运算、分层增量合并和递推查询的增量维护。[GraphBLAS](https://github.com/GraphBLAS/graphblas-api-c) · [RocksDB](https://github.com/meta/rocksdb/wiki/RocksDB-Overview) · [Differential Dataflow](https://www.cidrdb.org/cidr2013/Papers/CIDR13_Paper111.pdf)

## 图谱底库与局部更正

从 93,777,927 字节的 PBSLM Wikidata 分页底库重新读取全部 17,357,320 个起始实体与关系组合、17,357,321 个邻接边界和 20,614,279 个目标 ID，并逐项和原始二进制数组比较。8 次模拟更正分别只改写 1 个增量分片。627 项依赖查询失效并得到更新结果，其中 264 项在删除后返回空结果。1,024 项无关查询继续命中缓存。重开和撤销后，查询及压缩增量都恢复到预期版本。[底库报告](full-graph-report.json) · [增量行编码复测](full-graph-row-delta-report.json)

## 生长和压缩

合成流从 12,288 条关系生长到 786,432 条。每种分片配置都在重开后核对了全部 262,144 行。使用每分片最多 1,024 个起始 ID 的配置时，压缩事件内容使含来源、可撤销历史和 SQLite 索引的工作文件从 164.85 MB 降至 98.05 MB。再对邻接行内排序后的 ID 编码差值，工作文件降至 95.95 MB，其中压缩邻接为 1.61 MB。全部用十进制 MB。[原始生长报告](growth-report.json) · [事件压缩](growth-compressed-events-report.json) · [行编码](growth-row-delta-report.json)

同一工作库可导出为 3.89 MB 的 gzip 档案。基准逐项核对恢复后的 786,432 项活动来源记录、786,813 项历史记录、178 项事件和 257 个逻辑分片。导出约 3.7 秒，恢复约 20.9 秒。这个合成流直接使用整数 ID，带文本实体名的 ID 往返由独立测试覆盖。档案复现逻辑状态，查询缓存按需重建。[归档报告](archive-report.json) · [可恢复合成档案](synthetic-graph.jsonl.gz)

同一档案做二进制列编码。每次事务保留原记录顺序，把三列 ID 各自存成有符号差值，来源和存在状态合并编码。相同 XZ 预设下，原 JSONL 占 3,150,312 字节，二进制列占 1,346,092 字节。验证器逐字节还原全部 180 条记录与 786,813 条历史更改。该实验使用顺序分配的合成主体 ID，运行时仍通过 SQLite 定位并修改邻接分片。[列编码对照](archive-columns-report.json) · [二进制样本](synthetic-graph.columns.xz)

把 518,607 个实体 ID 全部一一映射到随机 62 位整数后，直接按列做差值由 1.35 MB 增至 9.07 MB，普通 JSONL 加 XZ 为 6.92 MB。按第一次出现的顺序给原 ID 分配归档内部编号，再单独写下可逆的 ID 对照表，总大小为 4.30 MB。原来的顺序 ID 采用同样内部编号时，含对照表的总大小为 1.20 MB。四次列编码均精确还原每条更改，随机 ID 对照的图结构和事务顺序一致。[随机 ID](archive-columns-random-ids-report.json) · [随机 ID 加对照表](archive-columns-random-ids-dictionary-report.json) · [顺序 ID 加对照表](archive-columns-dense-ids-report.json)

单库长跑保留 512 条活动关系，持续写入两轮更正并先撤回较早版本，再撤回较晚版本。每轮核对端点、路径证据和未受影响的缓存，定时重开同一 SQLite 文件并核对累计历史和数据库完整性。[单库进度](endurance-single-store-progress.json)

64 次子进程中断对照覆盖写入和撤销。故障点分别在写来源前、写压缩分片前、提交前、提交后返回回执前。重开核验通过，边、来源、缓存及事务版本恢复到预期状态。用相同事务标识重试时，每次只生效一笔。[中断恢复报告](crash-recovery-report.json)

在只读对照里，先从块首索引定位所需邻接行，再解码一块。每块 128 行的布局把合成增量邻接从 1.61 MB 增到 1.78 MB，将均匀随机查询的中位读出时间从约 4.30 ms 降至 0.55 ms。两种布局各缓存 24 块。所有候选布局均逐行核对了 262,144 行。读出计时只含暖文件页内的解码与查找，聚集查询的缓存命中耗时和端到端写入性能需采用相应口径。[分块读出对照](seekable-overlay-report.json)

用现有 SQLite 运行时将分片从 1,024 个起始 ID 缩小到 128 个，随机行读取中位从 4.30 ms 降到 0.54 ms。包含 128 条分散新增边的同一事务从 836 ms 降到 146 ms，重编码的增量数据约为 617 KB 和 104 KB。两个完整工作库均约 95.95 MB，重开后逐行核对通过。这些数字来自合成主键布局和本机 CPU，运行时可以直接用 `--page-shift 7` 开一个小分片库。[可写分片对照](growth-smaller-shards-report.json)

单个主体和关系拥有 100,000 个随机目标时，按目标 ID 范围切成 64 块，256 次分别提交的编辑累计重编码从 24.72 MB 降到 0.41 MB。编辑中位从 133.69 ms 降到 8.47 ms，压缩块总量从 96.6 KB 增到 102.4 KB。重开后全部目标与集合基准一致。这一对照的 SQLite 表只包含邻接块，来源日志和依赖缓存的成本另计。[高出度对照](hub-blocks-report.json)

可写运行时支持按有序目标切块。增量行超出设定条数后，将整行迁入目标块，后续编辑只重编码命中的块。单个合成主体的 100,000 个随机目标和 256 次编辑中，每块最多 768 个目标时，完整事务中位从 140.20 ms 降到 1.82 ms，累计重编码从 24.72 MB 降到 0.16 MB，完整库占用从 8.06 MB 变为 8.09 MB。读取全部目标仍需解码相关块。快照、撤销和无损归档也针对这一模式做了往返测试。[完整运行时报告](hub-runtime-report.json)

## 可还原的长链证据

原有输出为每个端点展开一条最短证据。多条路径共享前缀时，可以用一次记录加索引引用保留相同的逐边证据。设某段前缀被 \(n\) 个端点使用，展开保存 \(n\) 次，共享表保存一次，另给每个端点一个终点索引。JSON 形式的节点依次列出父节点索引、起点、关系、终点。父索引为 \(-1\) 表示已回到起点。按端点对应的索引向上追踪后反序即可还原。

在 1,024 边长链加一条捷径的控制中，1,025 条端点证据从 6,091,019 字节降至 32,445 字节，解开后与原输出逐边一致。中途撤销捷径后，系统重新计算出仍可达的长路径，再切断中间边时移除下游结论。这个大小比较基于返回的 JSON，图谱和索引成本见生长实验。[长链对照](deep-shared-report.json)

递推可重复一串不同类型的关系。给定 \((r_1,r_2)\) 时，接受完成至少一轮的端点。中间状态包含实体 ID 和当前步在关系序列中的位置，因此同一实体在不同位置仍可继续推导。用独立的集合反复求路径组合的闭包，对照核对了 32 个合成图里的 7,680 次查询和 5,100 条证据。期间执行 1,920 次写入、640 次撤销并逐库重开。所执行的类型序列仍由调用方明确提供。[组合递推对照](repeated-paths-report.json)

## 学习式关系识别

[后续可编辑知识库的泛化与联想对照](../graph_association/README.md)包含真实文档、留出措辞、少样本学习、联想更新和风险结果。

24,576 参数的候选分类器在三组独立种子的未见句式中，分别正确抽取 103、101、104 条有效断言，每组实际有 400 条。每个种子下 24 条可达链都未确认终点。所有对照链均返回空结果。模型输入含实体标记和提问指定的关系，结果只覆盖此合成语料。[关联结果](association-report.json)

配对复测保持实体候选、标签和请求关系一致，只改变叙述句式。24,576 参数方案在熟悉句式配新实体时三次都识别出 200 / 200 条有向边。切换到留出的措辞后，三次均为 0 / 200，识别出的断言均为终点标记。33,360,000 参数的冻结 BGE 加 1,155 参数分类头，在留出措辞上识别了 173–179 条终点标记和 0 / 200 条有向边，三次分别多报 45、49、0 条断言。两种方法的完整链均为 0 / 24。当前这个合成对照中，卡点位于从新措辞抽取有方向的关系边。[分项报告](association-encoder-report.json) · [逐链案例](association-encoder-cases.json.gz) · [编码器版本](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a)

在真实 Wikipedia 句子的 FewRel 对照中，调用方给出实体位置和关系名，模型只判断有向边的两个可能方向。冻结 BGE 加 384 参数的分类头在 15 个完全留出的关系上答对 640 / 900（71.11%），使用的是把实体名换成同一词的版本。保留实体名的独立训练配置答对 582 / 900（64.67%），默认先出现的实体为主体答对 508 / 900（56.44%）。方向分类在不同关系上的正确数为 26 至 58 / 60（遮盖实体名）。拟合、选点和留出各自使用不同的关系类型，并排除跨折重复句子和实体对。此试验提供了已知存在的关系作为输入，开放文本中的无关系判断、置信拒答和写库准确率仍需测量。[FewRel 论文](https://aclanthology.org/D18-1514/) · [样本索引](fewrel-direction-examples.json) · [方向报告](fewrel-direction-report.json) · [逐题结果](fewrel-direction-predictions.json.gz)

## 运行与复现

交互入口接受每行一个 JSON 请求。空库的第一批文本键从 4294967296 开始分配。已有 Wikidata 图谱使用 `--packed-base /path/to/full-tail-pages` 读取发布的精确分页文件。

```sh
python -m runtime.mutable_graph_cli --database /tmp/pbs-relations.sqlite <<'JSON'
{"operation":"entities","names":["north","south","office"]}
{"operation":"apply","token":"route","edits":[{"subject":4294967296,"relation":1,"target":4294967297,"source":"map","present":true},{"subject":4294967297,"relation":1,"target":4294967298,"source":"notice","present":true}]}
{"operation":"reason","start":4294967296,"relations":[1],"transitive":true,"remember":true}
{"operation":"revoke","token":"undo-route","target":"route"}
JSON
```

合成对照运行 `python -m evaluation.verify_mutable_graph --output /tmp/pbs-verify`。全量 Wikidata 对照运行 `python -m evaluation.benchmark_mutable_graph --exact /path/to/exact --packed /path/to/full-tail-pages --output /tmp/pbs-wikidata`。完整二进制索引由训练分区编译。复测时需要保留同一数据版本的精确与分页文件。[编译和发布方式](../graph_prefix_growth/README.md)

归档可用 `python -m runtime.mutable_graph_cli --database /tmp/pbs-restored.sqlite --restore synthetic-graph.jsonl.gz` 恢复。对有外部底库的档案，恢复时一并提供相同版本的 `--packed-base`。长链对照运行 `python -m evaluation.benchmark_deep_mutable_paths --lengths 32 128 512 1024 --output /tmp/pbs-depth`，JSON 交互请求可添加 `"shared_proofs":true` 取得共享前缀形式。

设置 `"repeat":true` 可重复整个 `relations` 序列。组合递推对照运行 `python -m evaluation.benchmark_repeated_graph_paths --output /tmp/pbs-repeated`。

软件双工入口复用当前调度器。文字问题声明起点和关系序列，`/feedback` 提交已确认的边更正，`/revoke` 撤销一个事务。在软件输出已经提交第一个 token 后输入更正的集成测试中，旧输出轮次在反馈提交后结束，新轮次报告更正结果。测试还核对了重开和撤销后的有序证据。[集成测试](../../../tests/test_mutable_graph_duplex.py)

```sh
python -m runtime.graph_duplex_cli --mutable --memory /tmp/pbs-duplex.sqlite <<'INPUT'
/feedback {"event_id":"route","slot":"graph","question":"initial route","answer":"[{\"subject\":1,\"relation\":1,\"target\":2,\"present\":true}]","source":"notice"}
{"start":1,"relations":[1]}
/wait
/revoke {"event_id":"undo","target_id":"route","source":"notice"}
/wait
INPUT
```

配对关联对照运行 `python -m evaluation.compare_graph_association_encoders --encoder /path/to/bge-small-en-v1.5 --output /tmp/pbs-association`。脚本核对编码器权重散列，从固定种子重建训练与留出例子，拟合两个分类器并保存对应的逐链输出。共享证据长跑通过给 `evaluation.verify_mutable_graph` 添加 `--shared-proofs` 来启用。

FewRel 方向对照运行 `python -m evaluation.fewrel_direction --data /path/to/FewRel/data --encoder /path/to/bge-small-en-v1.5 --output /tmp/pbs-fewrel`。脚本核对数据和权重的散列。可用发布的样本索引查回原始句子。[冻结数据来源](https://github.com/thunlp/FewRel/tree/278a2315d2138810a379cd8d5718914dc56e2582/data)

列编码对照运行 `python -m evaluation.benchmark_graph_archive_columns --archive synthetic-graph.jsonl.gz --output /tmp/pbs-columns`。独立恢复可用 `python -m evaluation.benchmark_graph_archive_columns --recover synthetic-graph.columns.xz --output /tmp/pbs-recovered.gz`，再用归档恢复命令重建 SQLite 库。合成样本实测生成了逐字节相同的 gzip 档案，并从中重放全部历史。

列编码对照可添加 `--relabel-seed 291169` 生成固定随机 ID，并用 `--dense-ids` 保存归档内部的可逆 ID 表。

单库长跑可用 `python -m evaluation.long_mutable_graph_history --output /tmp/pbs-long-history --seconds 300` 复测。

进程中断对照运行 `python -m evaluation.benchmark_graph_crash_recovery --output /tmp/pbs-crash-recovery`。

分块读出对照运行 `python -m evaluation.benchmark_seekable_graph_overlay --database /path/to/shift-10.sqlite --output /tmp/pbs-seekable`，生长对照可生成输入库。

高出度对照运行 `python -m evaluation.benchmark_graph_hub_blocks --output /tmp/pbs-hub-blocks`。
添加 `--runtime` 可复测完整事务。建立新库时可加 `--target-block-rows 768`，重开时沿用同一配置。
