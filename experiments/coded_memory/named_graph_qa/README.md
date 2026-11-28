# 自然问句到精确图索引的开发试验

将地点、首都和所在国家等固定问法解析为一至两步谓词。实体绑定取自 Wikidata5M 别名，编译时扫描整个别名源，阻止任务外实体同名造成的静默碰撞。12.55 MB 名称库含 124,765 个实体标签和 274,771 个名称键，其中 908 个被标记为多义。配合 7.29 MB 图索引的部署文件约为 19.83 MB。

NQ 的 226 道开发测试题均超出固定问法。TriviaQA 的 237 道中，有两道命中模板，但主体在当前图中无可用名称绑定。两组覆盖率均为零。

交互反例还发现，源别名把「1832 cholera epidemic」绑定到法兰西王国条目，把「2011 Jefferson County Alabama bankruptcy」绑定到县本身。曾接受全部别名的版本会为这样的问题沿正确谓词读取无关实体。当前默认仅使用各实体首个名称来绑定，也保留全部别名的对照参数。这项约束使两个反例弃答，首个名称本身的语义质量仍由来源决定。

[NQ 默认结果](nq-first_name.json) · [TriviaQA 默认结果](trivia-first_name.json) · [别名清单](alias-manifest.json) · [Wikidata5M 数据](https://deepgraphlearning.github.io/project/wikidata5m)
