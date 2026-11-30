# 相同参数预算下的证据编码对照

三组部署模型均使用 17,645,243 个神经参数，初始权重、DPR 证据训练数据和开发切分相同。反向编码复用原有主干参数。蒸馏按字符边界投影公开模型的跨度分布，只在最优端点与原始监督标签一致时采用。10,848 个训练段中，教师在 1,432 个有答案段和 4,079 个负段上满足此条件。部署只加载 PBSLM 阅读器。

| 方法 | NQ 精确匹配 | TriviaQA 精确匹配 | 开发推理峰值 GPU 张量 |
| --- | ---: | ---: | ---: |
| DPR 域适配 | 9/226 | 2/237 | 203.7 MB |
| 双向复用主干 | 7/226 | 3/237 | 251.8 MB |
| 训练时蒸馏跨度 | 12/226 | 3/237 | 203.7 MB |

三组的开发选择性覆盖率均为零。蒸馏有小幅开发收益，正式验收仍在冻结的基线和原生适配候选上运行。

[教师标签清单](teacher-targets.json) · [蒸馏训练](distilled-training.json) · [NQ 蒸馏结果](distilled-nq_open.json) · [TriviaQA 蒸馏结果](distilled-trivia_qa.json)

## 更大的证据训练分区

每个数据源的训练问答组从 3,000 组增至 12,000 组。训练用段落从 10,848 增至 43,088，保持相同的读出器初始权重和 3,000 步更新。扩充版在相同开发题与小型检索库上答对 NQ 10 / 226、TriviaQA 3 / 237，原蒸馏版为 12 / 226 和 3 / 237。四项独立分区重叠检查均通过，两个模型的认证覆盖率均为 0%。这个固定训练步数的比较没有观察到数据扩充带来提升。[数据清单](scaled-data-manifest.json) · [训练报告](scaled-training.json) · [NQ](scaled-development-nq_open.json) · [TriviaQA](scaled-development-trivia_qa.json)

17.65M 的受审计蒸馏版已发布。重新下载并校验模型、分词器和设置，随后在 CPU 加载并验证返回的字符证据跨度。[研究检查点](https://github.com/JiedonG-get/PBSLM/releases/tag/pbs-native-qa-research-v0.1) · [SHA-256](native-reader-release-SHA256SUMS)
