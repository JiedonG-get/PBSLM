# 可扩展的无损关系记忆

本轮研究从 2026-11-29 13:40:35 UTC 开始。连续研究窗口最早在 2026-11-30 01:40:35 UTC 满 12 小时。代码、对照协议、可公开的输入和聚合结果提交到 `research/coded-memory`。

[研究窗口进度](campaign.json) · [长跑计数](endurance-progress.json)

## 实现与核验协议

- 保留既有 Wikidata 编码中的实体 ID。新的文本键分配持久 ID，重开与撤销关系后仍可用同一个 ID。
- 底图使用既有的无损对象分页。独立存储层按起始实体范围保存压缩增量。修改以事务原子发布，读事务在同一版本读取底图与增量。只重新编码受影响的分片。
- 关系记录保留来源与当前版本。重放同一事务应得到相同回执，撤销可恢复之前的来源记录。基准分别报告文件字节数、逻辑字节数、修改页数、延迟分位数与内存使用。实验中的撤销保留历史记录。
- 固定关系路径是一组稀疏邻接表的连续组合。可递推的关系用有界遍历执行。写回的结论记录读过的邻接行。相关行变化后重新计算，从而处理另一路径、缺失补齐与旧路径被删除的情形。
- 以独立集合模型对照生长、重复提交、撤销、重开及推导更新。使用现有全量 Wikidata 分页库复测读出和局部修改。在合成留出上单独测所学关联选择的适用范围。

技术参照包括稀疏布尔矩阵运算、分层增量合并和递推查询的增量维护。[GraphBLAS](https://github.com/GraphBLAS/graphblas-api-c) · [RocksDB](https://github.com/meta/rocksdb/wiki/RocksDB-Overview) · [Differential Dataflow](https://www.cidrdb.org/cidr2013/Papers/CIDR13_Paper111.pdf)

## 全量图谱与局部更正

从 93,777,927 字节的分页 Wikidata 底图重新读取全部 17,357,320 个起始实体与关系组合、17,357,321 个邻接边界和 20,614,279 个目标 ID，并逐项和原始二进制数组比较。8 次模拟更正分别只改写 1 个增量分片。627 项依赖查询失效并得到更新结果，其中 264 项在删除后返回空结果。1,024 项无关查询继续命中缓存。重开和撤销后，查询及压缩增量都恢复到预期版本。[全量报告](full-graph-report.json)

## 生长和压缩

合成流从 12,288 条关系生长到 786,432 条。每种分片配置都在重开后核对了全部 262,144 行。使用每分片最多 1,024 个起始 ID 的配置时，压缩邻接数据为 3.67 MB。压缩事件内容后，同条件下含来源、可撤销历史和 SQLite 索引的文件由 164.85 MB 降至 98.05 MB。这两项字节数衡量的范围不同，全部用十进制 MB。[原始生长报告](growth-report.json) · [事件压缩生长报告](growth-compressed-events-report.json)

## 学习式关系识别

24,576 参数的候选分类器在三组独立种子的未见句式中，分别正确抽取 103、101、104 条有效断言，每组实际有 400 条。每个种子下 24 条可达链都未确认终点。所有对照链均返回空结果。模型输入含实体标记和提问指定的关系，结果只覆盖此合成语料。[关联结果](association-report.json)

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
