# DPR 正负证据对的 PBSLM 训练对照

从官方 DPR 的两组训练资源流式选取每组 3,000 个问题。每题使用一个带字面答案跨度的标注正段和一个不含答案别名的困难负段。与两组公开留出、开发、校准和历史开发问句作规范化精确去重，重叠均为零。公开来源、下载对象标识、输入前缀哈希及本地训练文件哈希随报告发布。

沿用平衡抽样与拒答间隔，对同一 17.65M 参数原生阅读器初始化训练 3,000 步。同一开发题及检索缓存下，NQ 答对 9/226，TriviaQA 答对 2/237，选择性覆盖均为零。原域适配版分别答对 9/226、1/237。该训练数据替换在当前样本和架构下产生的改善较小。正式评测继续按照独立冻结配置运行。

[数据清单](data-manifest.json) · [训练设置](training.json) · [指标](metrics.jsonl) · [NQ](nq_open.json) · [TriviaQA](trivia_qa.json) · [DPR 训练资源](https://github.com/facebookresearch/DPR#resources--data-formats)
