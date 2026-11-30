# 概念级知识库研究

本轮研究从 2026-11-29 22:44:27 UTC 开始。最早到 2026-11-30 10:44:27 UTC 满 12 小时。工作和评测持续发布到 `research/coded-memory`。

[实时进度](campaign.json) · [概念写入长时核验](endurance-progress.json) · [别名撤回与恢复长时核验](lexical-endurance-progress.json) · [真实层级图长时核验](wordnet-endurance-progress.json)

## 第一阶段

- 给概念分配独立于词形的持久 ID。同一词形可指向多个概念，多个同义表达可引用同一 ID。记录别名、语境证据和事实的来源，并在同一版本里完成消歧与写入。
- 先比较只有词形的基线、局部语境分数和小型上下文编码器。明确区分判断两个用法是否同义、从给定义项中找正确概念、发现尚未登记的新义项。只有明确证据支持同一概念时才允许收录关系。
- 合成测试提供明确的概念、可逆更正和中英歧义例子。英文真实评测先使用有公开标签的 WiC 和 WordNet 3.0。误归并率、覆盖率、长链连通性、来源一致性、模型大小、显存和本机磁盘分别计量。开放问答沿用单独的验收口径。[WiC](https://aclanthology.org/N19-1128/) · [WordNet](https://wordnet.princeton.edu/) · [开放问答协议](../OPEN_QA_PROTOCOL.md)

## 首批留出与运行结果

- WiC 官方 1,400 道测试里，直接按同一词形归并答对 700 道。词重叠答对 775 道，使用 BGE 语境并遮住目标词的训练头答对 868 道。在 900 个训练中未见的词形与词性组合上，该模型答对 556 道。合并阈值升至 0.95 时只接纳七个同义判断，观察到零次误归并。这个样本数量无法证明自动归并已达低风险。[WiC 报告](wic-report.json) · [逐题分数](wic-predictions.json.gz)
- WordNet 3.0 的 10,133 个概念以别名和释义编进 12.60 MB 工作库，建立用时 16.9 秒。ALLamended 的 4,917 条标注义项都在库内。词典首义项答对 2,995 条，遮词语境与释义相似度混合答对 2,021 条。当前可用的词重叠收录规则接纳 413 条，其中 246 条分错。概念结构已可用，自动消歧的可靠性仍需改进。[义项对照](inventory-report.json) · [逐题义项](inventory-predictions.json.gz) · [真实 WSD 数据](https://github.com/SapienzaNLP/wsd-hard-benchmark/tree/74ff055519b3c426330df9974a6603a0e638a3db)
- 双工软件调度共通过 32 次中英更正回放。歧义输入都暂缓，版本未推进。明确输入产生竞争事实后改为拒答，撤销竞争事实恢复原应答。更正提交后旧轮次继续发出的文字 token 为零。[双工报告](duplex-report.json) · [逐次事件](duplex-traces.json.gz)
- 用概念证据对冻结候选重排，Natural Questions 从 619/3,610 变为 618/3,610，TriviaQA 从 3,942/11,310 变为 3,977/11,310。总模型为 81.53M 参数。两个数据集的认证覆盖率均为零。此对照沿用已有读出候选和独立认证折。[开放问答对照](open-qa-report.json)

## 从标注语境学习概念原型

在与评测隔离的 SemCor 语料中，每个概念最多保存 16 个训练语境。从目标词所在位置的隐藏状态和遮住目标词的句向量计算一个原型，共覆盖 5,662 个概念。原型的 FP32 数组是 26.09 MB，包含概念 ID、频数、缩放因子的 INT8 文件为 6.71 MB。编码器有 33.36M 参数，训练和评测期间 CUDA 峰值约 560 MB。

ALLamended 中，浮点原型在 4,917 条中回答 4,757 条，答对 3,169 条。INT8 版答对 3,168 条。词典首义项答对 2,995 条。42D 特设对照上，浮点原型在 296 次作答中只答对 14 次。该组结果记录了同族标注原型与强语义迁移之间的差距。[原型报告](prototype-report.json) · [逐题结果](prototype-predictions.json.gz) · [固定语料版本](https://github.com/nltk/nltk_data/blob/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/semcor.zip)

用 1,351 个多义词组作同词不同义的对比训练，将原型向量从 1,152 维投影到 192 维。221,568 个投影参数、INT8 码、比例系数和义项索引的合计为 2.15 MB。等样本对照在 ALLamended 的 4,757 次作答中答对 3,154 条，压缩投影答对 3,146 条。42D 上两者都只答对十余条。这个方案降低了原型占用，漏检和错分继续单独计量。[投影结果](metric-report.json)

组合释义、原型和相对分数后，不含频率先验的候选排序在 42D 答对 82/370，包含词典和语料频率先验时答对 20/370。选择较高分差后前者仍错 33/39。在 ALLamended 中，原型和释义融合分别答对 3,262 和 3,179 条。融合参数只用 S10amended 的一部分学习，42D 是有意排除了词典首义项的困难对照。[多证据融合](fusion-report.json)

把语境和候选释义一起送入同一编码器，用 SemCor 的同词不同义项配对训练末四层。1,200 步后，33.36M 参数的模型在 ALLamended 答对 2,626/4,917，在 42D 答对 172/370。42D 的高分差子集仍错 16/58。量化后的调整权重占 14.22 MB，训练与评估 CUDA 峰值约 494 MB。[联合编码报告](gloss-ranker-report.json) · [逐题结果](gloss-ranker-predictions.json.gz) · [GlossBERT 方法参考](https://aclanthology.org/D19-1355/)

将训练增加到 12,000 步并更新 8 层后，ALLamended 达到 3,283/4,917，42D 回落至 154/370。以相同分差 3.0 接纳时，ALLamended 上 1,303 次作答仍错 130 次。更长训练和更多可训练层同时变化。增量权重约 28.44 MB，训练和评估 CUDA 峰值约 816 MB。[加长训练报告](gloss-deep-report.json) · [逐题分差](gloss-deep-predictions.json.gz) · [模型参数](gloss-deep.pt)

固定随机种子，分别控制训练步数和可更新层数。在 1,200 步下增加训练层，ALLamended 从 2,626 提升至 3,005，42D 从 172 提升至 179。固定四层，把步数增至 12,000，ALLamended 提升至 2,910，42D 降至 138。八层训练 6,000 步在两组分别答对 3,263 和 168 条。稀有义项准确率对训练预算的响应与常规留出不同。[8 层 1,200 步](gloss-8layers-1200-report.json) · [4 层 12,000 步](gloss-4layers-12000-report.json) · [8 层 6,000 步](gloss-8layers-6000-report.json)

先按原型找候选，再用语境与释义联合打分。ALLamended 每个词只精排原型的前两项时答对 3,296/4,917，组合数由全量精排的 32,962 降为 9,304。42D 的正确数从 154 降到 70。保留全量候选并以开发集表现选定 0.75 的联合分数权重后，两组分别答对 3,424 和 122。两套编码器加投影合计 66.94M 参数。这次通过全量打分复核各候选方案，因此组合数用于表示计算预算。[候选与精排对照](cascade-report.json)

两个评分器共用已逐元素核对的词嵌入和前四层后，独立参数降为 47.93M。模型载入后的 CUDA 分配从 266.90 MB 降至 199.34 MB。重复跑三组留出，作答计数、错误计数、候选计算数逐项一致。共享版本评测峰值 CUDA 分配约 529 MB。[共享权重复核](cascade-shared-report.json)

## 中文真实语境

MCL-WiC 的中文开发集按词形哈希拆为 714 条训练和 286 条阈值选择样本。中文测试集的 1,000 条语境使用训练未见词形与词性组合。词形和字符重叠各答对 500 条。遮住目标词后，直接比较其语境向量答对 691 条。保留词形并训练分类头答对 683 条，在默认阈值下有 108/399 次误归并。提高阈值到 0.80 只接纳 1 条，无法证明低风险。中文编码器与分类头有 24.35M 参数，评测峰值 CUDA 约 320 MB。[中文结果](chinese-wic-report.json) · [逐题分数](chinese-wic-predictions.json.gz) · [MCL-WiC 论文](https://aclanthology.org/2021.semeval-1.3/)

概念收录和查询支持可选的 `part_of_speech`。在相同 4,917 条 ALLamended 语境上，提供词性后候选从 38,449 个减少至 32,642 个。词重叠规则接纳数由 413 增至 436，正确数由 167 增至 176，错误占已接纳的比例几乎相同。工作库约 17.65 MB。[词性成对对照](inventory-typed-report.json)

## 自动归纳新义项

同一个词的语境可由两种聚类办法归纳。单链接受任意一对跨簇语境达到阈值，完全链接要求所有跨簇语境都达到阈值。在 ALLamended 的 13,443 对标注语境上，按词形归并误并 2,877 对。以开发集确定阈值后，单链误并 2,270 对、保留 94.1% 的正确归并，完全链误并 530 对、保留 40.5%。两种方法的覆盖取舍较大，报告同时公布相同阈值的结果。测试排除了训练和开发中已见的完整句子，聚类以同词形和词性为单位。[义项归纳对照](induction-report.json)

同义词跨词形对照从 ALLamended 配出 72 对同义和 72 对异义用法，其中 58 对异义用法沿用同义组的词形。只检查两词有无公共词典义项会误并 59 对。同词语境上学出的遮词模型接纳 11 对，6 对是误并。阈值仅用六个开发对照选定，继续扩大独立标注样本再判断跨词形自动归并的可靠性。[跨词形对照](alias-transfer-report.json) · [逐对结果](alias-transfer-pairs.json.gz)

在 5,662 个原型中直接搜索，ALLamended 上有正确原型的 4,409 条语境里，保留目标词时前十名包含 3,955 个正确义项。将目标词遮住后只包含 21 个。保留字典别名限制并遮词时，前十名包含 4,341 个。当前原型搜索高度依赖词形信号，遮盖目标词的这一组还包含训练与查询表示的分布差异。[开放词表对照](open-vocabulary-report.json)

在 35,341 个训练语境中也遮住目标词，重新建立同样 5,662 个概念的语境索引，前十名命中由 21 增至 378。限定词典候选时前十名命中为 4,381。真实新词的语境检索仍需要额外的概念标识或词形证据。[对称遮词对照](open-vocabulary-matched-report.json)

进一步用有标注的遮词语境与词典释义做对比训练。量化后的混合索引覆盖 10,133 个义项，文件为 3.14 MB，推理使用 33.58M 参数。在不看目标词、搜索整个候选库时，ALLamended 的前十命中为 585 / 4,917。限定词典义项时，508 条在训练语料中没有标注用例的题，纯释义投影首选正确 267 条，释义混合语境原型首选正确 208 条。42D 上纯释义首选正确 192 / 370。覆盖更多未见义项要保留释义信息。[遮词与释义对齐](masked-alignment-report.json) · [投影与量化语境库](masked-alignment.pt)

中英文词形现在可以由词典的明确映射编入同一个义项 ID。导入 3,695 个候选义项并在 1,000 个 MCL-WiC 中英例子上查询，529 个例子的两个词都能找到候选，317 个例子存在共享义项，其中 143 个属于不同语境义项。用 4,096 个不属于测试候选的中英词典义项对齐两套编码器，配对 AUC 为 0.734，遮词后为 0.714。参数总量 57.46M。这些分数测量排序能力，图谱写入仍会核对具体语境。在 18 条含非连续目标词的样本中，目标片段按原顺序拼接后再编码。[中英实验](bilingual-report.json) · [逐题结果](bilingual-traces.json.gz) · [Chinese Open Wordnet](https://bond-lab.github.io/cow/)

## 概念层级与关联

WordNet 3.0 与 Chinese Open WordNet 的中英概念库共收录 117,671 个概念，42,300 个同时有中英文词形。重新打开 SQLite 后，逐项核对了全部概念 ID、117,659 条定义以及 286,748 个带词性的词形与义项绑定。完整工作库为 242.73 MB，逻辑归档为 13.14 MB，编译和全量核验峰值内存约 701 MB。[全量编译报告](catalog-report.json) · [可恢复概念库](bilingual-catalog.jsonl.gz) · [中文词网授权](COW-LICENSE.txt)

从真实义项中选择 256 个概念作为查询起点，载入它们的上位概念，得到 606 个概念和 612 条关系。递推得到的上位集合与独立实现逐项一致。24 次撤回和恢复一条关系的对照均通过。压缩档案约 75.8 KB，恢复后重新核对全部 256 个集合。提供词典释义作为明确语境时，174 组不同别名都归到同一概念 ID。[层级关系报告](hypernym-report.json) · [ID 对照](hypernym-concept-ids.json) · [可恢复样本](hypernym-concepts.jsonl.gz) · [WordNet 授权](WORDNET-LICENSE.txt)

用 `concept_anchor_candidates` 可检查哪些义项有路径通向另一个已绑定的概念。在 128 道根据标注义项构造的对照中，127 个正确绑定的上位概念都保留了原义项，52 次把候选缩到一个。在换成错误上位概念的对照中，126 个成功绑定的锚点有 109 个给出唯一错误候选。锚点来自构造实验时提供的关系信息。接口返回候选和逐跳证据，实际用法仍需核对锚点。24 次撤回和恢复相关边都通过。[锚点对照](anchor-report.json) · [逐题轨迹](anchor-traces.json.gz)

长时核验在单个包含 1,469 个真实 WordNet 概念的库中循环撤回一条边、引入独立来源、恢复原状态。每轮核对候选集合、有序证据和来源，每 48 轮重新打开同一个库并验证数据库完整性。[单库增长进度](wordnet-endurance-progress.json)

## 使用

在 `python -m runtime.mutable_graph_cli --database /tmp/concepts.sqlite` 发送下列 JSONL 行。语境给出可以消歧的上下文。义项不足时，`ingest_concept_fact` 返回 `deferred`，之后可以补上已核验例句再提交。

概念路径会在当前读快照中复核历史观察的语境绑定。当别名更正令原观察有歧义时，只停用该观察对路径的支持。独立确认的其他证据仍可支持这条边。撤销更正后，原观察可以重新支持路径。

可用 `withdraw_concept_support` 指定概念 ID、别名或语境以及来源。各来源独立支持同一条记录，撤回其中一个来源后仍可使用其他来源。

`correct_concept_alias` 可把指定来源的别名从原概念移到更正后的概念。若提供词性，词性索引和通用索引在同一事务更新。其他来源仍可给出不同的绑定，运行时会保留这些候选及其语境。撤销事务可恢复原绑定。

用 `concept_associate` 可通过已核验示例归纳路径。查询起点使用 `binding`，示例的 `start` 和 `targets` 也使用带语境的词形。传入 `alphabet` 与 `maximum_length` 可搜索候选路径。每个绑定和路径证据均来自同一快照。撤销示例证据后，下一次查询会重新检查曾经归纳出的路径。

```jsonl
{"operation":"register_concept","token":"finance","key":"金融机构","aliases":[["zh","银行"]],"examples":[["zh","贷款存款办理业务"]],"source":"gloss"}
{"operation":"register_concept","token":"money","key":"金融产品","aliases":[["zh","房贷"]],"examples":[["zh","住房按揭抵押贷款"]],"source":"gloss"}
{"operation":"ingest_concept_fact","token":"offer","subject":{"text":"银行","context":"办理贷款存款业务","language":"zh"},"relation":1,"target":{"text":"房贷","context":"住房按揭抵押贷款","language":"zh"},"source":"confirmed-note"}
{"operation":"concept_path","binding":{"text":"银行","context":"存款贷款办理业务","language":"zh"},"relations":[1]}
{"operation":"revoke","token":"undo-offer","target":"offer"}
```

复测入口为 `evaluation.concept_memory_endurance`、`evaluation.concept_wic`、`evaluation.concept_inventory`、`evaluation.concept_duplex` 和 `evaluation.concept_open_qa`，均可用 `--help` 查看输入路径。真实语料报告附输入 SHA-256。双工对照使用软件文字输出计时。

已公开两个 WiC 小型分类头、INT8 语境原型和 192 维投影。它们用于复现实验。原始文本上下文模型从固定版本另行加载。[遮词分类头](wic-target-masked.pt) · [保留词形分类头](wic-target-visible.pt) · [原型](prototypes.pt) · [投影和量化原型](metric.pt) · [固定编码器](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a)

可给图谱 CLI 增加 `--concept-metric /path/to/metric.pt --concept-encoder /path/to/bge-small-en-v1.5`，再用 `propose_concept` 提交 `tokens`、零起始 `position` 和可选的 `part_of_speech`。候选来自当前库登记的概念，返回概念 ID、分数和快照版本。查候选时只解码参与打分的量化行。候选结果由调用方确认，写入另走图谱事务。

可再加 `--concept-gloss /path/to/gloss-deep.pt --concept-gloss-limit 2`，对有词典释义的部分候选做联合评分。返回采用的释义边、来源和首轮原型分数。需要查看全量词典义项时可提高候选数。

新概念可用 `register_concept` 的 `definitions` 字段加入已确认的释义，格式为 `[[语言, 释义]]`，释义和语境用例各自保留来源。词表外新概念的英文释义立即参与联合评分。对照用六个新造词，每个登记两个义项，12 个合成语境都选对首义项。六次撤回和恢复释义都逐项复核候选与分数。[新概念回放](live-definitions-report.json) · [候选轨迹](live-definitions-traces.json.gz)

联合评分每个概念最多读取四条有效释义，并返回得分最高的那条来源。撤回最高分释义的实验立即使用另一条有效释义，撤销后精确恢复原结果。[多释义回放](live-definitions-multiple-report.json)

在同一批 256 条运行时样本上，两候选精排将首选正确数从单次编码的 167 条变为 168 条，同时把正确义项的候选覆盖从 227 条降至 219 条。中位延迟从 11.16 ms 增至 20.80 ms，当前评分路径使用 47.93M 个独立参数。[运行时精排对照](proposer-gloss-report.json)

在 ALLamended 等距抽取的 256 条语境中，CLI 同款接口给出 245 组候选，227 组包含正确义项，165 组将正确义项排第一。单请求的中位延迟包括图谱检索和语境编码，在 GPU 环境约为 19.34 ms。撤回候选的词典别名后，下一版本的候选列表立即移除该义项，撤销时恢复原排序。[运行时对照](proposer-audit-report.json)

如果已核验一对语境的具体义项，可用 `confirm_concept_fact` 写入对应关系。请求结构与 `ingest_concept_fact` 一致，另传 `confirmation`，其中包含核验后的 `subject`、`target` 概念 ID 和检查时的 `version`。版本过期时重新取候选。写入后保留两端的语境与别名来源，撤回所用别名时该条观察暂停参与概念推理。

在 13,934 条独立语境上学习线性投影，单次编码即可近似两次编码生成的查询向量。在 ALLamended 上，首选命中数由 3,146 变为 3,152，4,757 次候选排序中有 4,611 次选中同一个概念。42D 由 13 变为 11。相同 256 条语境的运行时中位延迟从 19.34 ms 降到 11.16 ms，首选命中数从 165 变为 167。图谱 CLI 可加 `--concept-single-pass /path/to/single-pass.pt` 启用。[蒸馏评估](single-pass-report.json) · [运行时对照](proposer-single-pass-report.json) · [单次编码投影](single-pass.pt)

对同一组训练语境，另比较每个义项的平均向量和最多四个代表用例。ALLamended 上平均向量答对 3,177/4,757，取最相似用例答对 2,770/4,757，平均向量与最相似用例等权混合答对 3,045/4,757。多向量文件包含 22,951 个量化向量，共 4.64 MB。[多用例对照](exemplar-report.json)
