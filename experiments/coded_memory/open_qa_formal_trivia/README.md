# TriviaQA 正式留出结果

81,529,346 参数的公开阅读器使用 6,444,478,464 字节的冻结知识库，读取 BM25 前十段。原生阅读器与域适配阅读器使用同一批检索结果。

| 独立审计 | 作答正确 | 精确匹配 | 选择性覆盖 |
| --- | ---: | ---: | ---: |
| 公开阅读器 | 3,797 / 11,313 | 33.56% | 0% |
| 原生 PBSLM | 276 / 11,313 | 2.44% | 0% |
| 域适配 PBSLM | 454 / 11,313 | 4.01% | 0% |
| 蒸馏 PBSLM | 584 / 11,313 | 5.16% | 0% |

官方验证集有 3 道题与声明的 SQuAD2 训练问句重叠。报告保留完整验证集和排除后 11,310 道题的统计。两组均通过 30% 精确匹配门槛。8,192 道校准题上的拒答规则均无法认证 1% 错误率上界，选择性覆盖也低于 20% 门槛。零覆盖的错误率和上界记为空。

[公开阅读器报告](external/report.json) · [独立审计](external/independent-audit.json) · [正式评测协议](../OPEN_QA_PROTOCOL.md) · [实时进度](../open_qa_progress/README.md)

原生 PBSLM 的权重参数为 17,645,243，与 Natural Questions 阶段相同。作答和拒答未达到验收门槛。[原生阅读器报告](native/report.json) · [独立复核](native/independent-audit.json)

同参数的域适配模型较原生模型多答对 178 道题。两种原生模型峰值 GPU 张量分配约 203.10 MB，公开阅读器为 405.02 MB。三个模型全部完成两个数据集的正式留出，均未达到联合验收条件。[域适配报告](adapted/report.json) · [独立复核](adapted/independent-audit.json) · [两组活动验收](campaign.json)

蒸馏复测沿用 17,645,243 个参数和冻结检索。排除声明训练数据重叠后，11,310 道问题仍答对 584 道。峰值 GPU 张量分配为 203.10 MB。和 NQ 一样，精准率与低风险覆盖都有较大差距。[蒸馏模型报告](native_distilled/report.json) · [独立复核](native_distilled/independent-audit.json)

标题检索与来源合并使用 81.53M 参数的域适配公开读出器和 40 条证据，答对 4,667 / 11,313（41.25%）。排除 3 道声明训练数据重叠题后，答对 4,664 / 11,310（41.24%）。拒答校准认证覆盖为零。十二参数的证据重排在后一组答对 4,693 道，认证覆盖仍为零。[来源合并报告](title_fusion/report.json) · [独立复核](title_fusion/independent-audit.json) · [证据重排](../open_qa_candidate_calibration/title-fusion-trivia_qa.json)
