# 真实知识图谱的编码测量

取 Wikidata5M 训练分区的前 1,000,000 条三元组，保留同一实体关系的全部对象。共有 976,456 个实体与关系地址。地址经过三位置代数求解，对象邻接表保存在内存映射的整数数组。

精确地址、偏移与对象数组共 15,717,476 字节。代数地址、偏移与对象数组共 12,983,600 字节。100,000 次已登记抽样全部恢复正确。99,867 次库外查询误接收 27 次，成员指纹为十二位。全部构建约束也在发布前核验。

公开的 triples.tsv.gz 是本轮使用的百万条真实数据，大小约 6.08 MB。完整原始包哈希、成员路径和各部署文件哈希均在 manifest.json 中。结构化数据采用 Wikidata CC0。语言问句接口使用显式 Wikidata 实体和关系 ID，当前编码测量只比较存储与读出。

[正式测量](report.json) · [来源与校验](manifest.json) · [百万三元组](triples.tsv.gz) · [原项目](https://deepgraphlearning.github.io/project/wikidata5m) · [Wikidata 许可](https://www.wikidata.org/wiki/Wikidata:Licensing)
