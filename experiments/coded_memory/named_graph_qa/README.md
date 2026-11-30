# 自然问句到精确图索引的开发试验

将地点、首都和所在国家等固定问法解析为一至两步谓词。实体绑定取自 Wikidata5M 别名，编译时扫描整个别名源，阻止任务外实体同名造成的静默碰撞。12.55 MB 名称库含 124,765 个实体标签和 274,771 个名称键，其中 908 个被标记为多义。配合 7.29 MB 图索引的部署文件约为 19.83 MB。

NQ 的 226 道开发测试题均超出固定问法。TriviaQA 的 237 道中，有两道命中模板，但主体在当前图中无可用名称绑定。两组覆盖率均为零。

交互反例还发现，源别名把「1832 cholera epidemic」绑定到法兰西王国条目，把「2011 Jefferson County Alabama bankruptcy」绑定到县本身。曾接受全部别名的版本会为这样的问题沿正确谓词读取无关实体。当前默认仅使用各实体首个名称来绑定，也保留全部别名的对照参数。这项约束使两个反例弃答，首个名称本身的语义质量仍由来源决定。

[NQ 默认结果](nq-first_name.json) · [TriviaQA 默认结果](trivia-first_name.json) · [别名清单](alias-manifest.json) · [Wikidata5M 数据](https://deepgraphlearning.github.io/project/wikidata5m)

扫描完整训练分区的 20,614,279 条边，保留十个与解析模板对应的谓词，共 2,547,464 条边。扩展名库有 5,815,772 个键，占 261.54 MB。NQ 226 道开发题中仅有一道作答，按精确匹配计错。模型输出西班牙语人名，答案给出英语尊称，两者在别名库中绑定到同一实体。TriviaQA 237 道开发题全部弃答。扩大图与增加模板仍只能覆盖少数自然问法。

[扩展图清单](expanded-packed-graph-manifest.json) · [名称清单](expanded-alias-manifest.json) · [NQ](expanded-nq_open.json) · [TriviaQA](expanded-trivia_qa.json)

将相邻名称编码为前缀长度、后缀和实体 ID，再分组压缩。128 条一组时，SQLite 页分配使整文件增至 277.55 MB。256 条和 512 条一组时，分别降至 175.98 MB 和 151.40 MB。512 条一组节约约 42%，逐项验证全部 5,815,772 个绑定，保留两组开发题的作答和弃答计数。20,000 次混合查找结果逐项相同，原表和分页表的中位延迟分别为 9.49 和 44.75 微秒。原表在磁盘，分页表暂存在内存文件系统，两者均经过热读。

[128 条](alias-pages-128.json) · [256 条](alias-pages-256.json) · [512 条](alias-pages-512.json) · [随机读取](alias-lookup-pilot.json) · [分页编译器](../../../evaluation/pack_graph_aliases.py)
