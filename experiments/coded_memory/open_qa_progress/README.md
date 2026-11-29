# Natural Questions 与 TriviaQA 开放问答进度

快照时间为 2026-11-29T00:02:24.641679+00:00。验收使用小于 100M 神经参数的系统，
每个数据集需达到至少 30% 精确匹配率。风险校准的留出问答需达到至少 20% 覆盖率，
且已回答错误率的独立单侧 95% 上界不超过 1%。

校准题、开发题和官方验证题按冻结的 ID 哈希分区。文件仅包含实验元数据和聚合值。
数据集原文、问答内容、答案别名、检索段落和逐题预测不随快照上传。

## 独立训练知识库

- knowledge-ranked: building, documents 174,609, passages 5,046,045, database_bytes 5,370,945,536.
- trivia-report.json: finished.

## 阅读器训练

- native-reader: finished, 17,645,243 参数, 第 15,000 步.
- native-query-aware: finished, 18,237,371 参数, 第 15,000 步.
- native-adapted: finished, 17,645,243 参数, 第 3,000 步.
- adaptation-disjoint: finished.
- native-balanced: finished, 17,645,243 参数, 第 3,000 步.
- native-dpr-span: finished, 17,645,243 参数, 第 3,000 步.
- native-dpr-reverse: finished, 17,645,243 参数, 第 3,000 步.
- native-dpr-distilled: finished, 17,645,243 参数, 第 3,000 步.
- public-dpr-control: finished, 81,529,346 参数, 第 3,000 步.
- public-candidate-verifier: finished, 4,386,049 参数, 第 1,500 步.

## 开发集观察

- development-disjoint-adapted-nq_open: 226 题，EM 3.98%，覆盖率 100.00%，参数 17,645,243。
- development-disjoint-adapted-trivia_qa: 237 题，EM 0.42%，覆盖率 100.00%，参数 17,645,243。
- development-disjoint-balanced-nq_open: 226 题，EM 3.10%，覆盖率 100.00%，参数 17,645,243。
- development-disjoint-balanced-trivia_qa: 237 题，EM 0.42%，覆盖率 100.00%，参数 17,645,243。
- development-disjoint-dpr-distilled-nq_open: 226 题，EM 5.31%，覆盖率 100.00%，参数 17,645,243。
- development-disjoint-dpr-distilled-trivia_qa: 237 题，EM 1.27%，覆盖率 100.00%，参数 17,645,243。
- development-disjoint-dpr-reverse-nq_open: 226 题，EM 3.10%，覆盖率 100.00%，参数 17,645,243。
- development-disjoint-dpr-reverse-trivia_qa: 237 题，EM 1.27%，覆盖率 100.00%，参数 17,645,243。
- development-disjoint-dpr-span-nq_open: 226 题，EM 3.98%，覆盖率 100.00%，参数 17,645,243。
- development-disjoint-dpr-span-trivia_qa: 237 题，EM 0.84%，覆盖率 100.00%，参数 17,645,243。
- development-disjoint-native-nq_open: 226 题，EM 1.33%，覆盖率 100.00%，参数 17,645,243。
- development-disjoint-native-trivia_qa: 237 题，EM 0.00%，覆盖率 100.00%，参数 17,645,243。
- development-disjoint-paged-nq_open: 226 题，EM 7.52%，覆盖率 100.00%，参数 81,529,346。
- development-disjoint-paged-trivia_qa: 237 题，EM 13.92%，覆盖率 100.00%，参数 81,529,346。
- development-disjoint-public-dpr-nq_open: 226 题，EM 8.85%，覆盖率 100.00%，参数 81,529,346。
- development-disjoint-public-dpr-trivia_qa: 237 题，EM 12.66%，覆盖率 100.00%，参数 81,529,346。
- development-disjoint-public-nq_open: 226 题，EM 7.52%，覆盖率 100.00%，参数 81,529,346。
- development-disjoint-public-trivia_qa: 237 题，EM 13.92%，覆盖率 100.00%，参数 81,529,346。
- development-disjoint-query-attn-nq_open: 226 题，EM 1.33%，覆盖率 100.00%，参数 18,237,371。
- development-disjoint-query-attn-trivia_qa: 237 题，EM 1.69%，覆盖率 100.00%，参数 18,237,371。
- development-nq_open: 82 题，EM 0.00%，覆盖率 100.00%，参数 81,529,346。
- development-trivia_qa: 75 题，EM 2.67%，覆盖率 100.00%，参数 81,529,346。
- ranked-development-nq_open: 82 题，EM 7.32%，覆盖率 100.00%，参数 81,529,346。
- ranked-development-trivia_qa: 75 题，EM 12.00%，覆盖率 100.00%，参数 81,529,346。
- retrieval-study-bm25-nq_open: 226 题，EM 7.52%，覆盖率 100.00%，参数 81,529,346。
- retrieval-study-bm25-trivia_qa: 237 题，EM 13.92%，覆盖率 100.00%，参数 81,529,346。
- retrieval-study-focused-nq_open: 226 题，EM 7.08%，覆盖率 100.00%，参数 81,529,346。
- retrieval-study-focused-trivia_qa: 237 题，EM 10.97%，覆盖率 100.00%，参数 81,529,346。
- retrieval-study-neural-nq_open: 226 题，EM 7.08%，覆盖率 100.00%，参数 85,915,395。
- retrieval-study-neural-trivia_qa: 237 题，EM 12.66%，覆盖率 100.00%，参数 85,915,395。

## 完整留出评测

当前阶段为 finished。

- external-nq_open 进度为 11,802 / 11,802 题。
- external-trivia_qa 进度为 19,505 / 19,505 题。
- native-nq_open 进度为 11,802 / 11,802 题。
- native-trivia_qa 进度为 19,505 / 19,505 题。
- native-adapted-nq_open 进度为 11,802 / 11,802 题。
- native-adapted-trivia_qa 进度为 19,505 / 19,505 题。
- external-nq_open 已独立复核，答对 597 / 3,610，精确匹配率 16.54%，选择性覆盖率 0.00%。
- external-trivia_qa 已独立复核，答对 3,797 / 11,313，精确匹配率 33.56%，选择性覆盖率 0.00%。
- native-nq_open 已独立复核，答对 71 / 3,610，精确匹配率 1.97%，选择性覆盖率 0.00%。
- native-trivia_qa 已独立复核，答对 276 / 11,313，精确匹配率 2.44%，选择性覆盖率 0.00%。
- native-adapted-nq_open 已独立复核，答对 139 / 3,610，精确匹配率 3.85%，选择性覆盖率 0.00%。
- native-adapted-trivia_qa 已独立复核，答对 454 / 11,313，精确匹配率 4.01%，选择性覆盖率 0.00%。

## 来源合并的后续留出

- public-dpr-title-fusion-nq_open 已独立复核，答对 786 / 3,610，精确匹配率 21.77%。
- public-dpr-title-fusion-trivia_qa 已独立复核，答对 4,667 / 11,313，精确匹配率 41.25%。

机器可读数据见 [progress.json](progress.json)。
