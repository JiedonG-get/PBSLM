# PBSLM — Parallel Block State Language Model

**以持续 Online 运行为首要目标的模型与系统研究原型。**

我们希望模型在输入不断到达时持续维护理解状态，能够选择说或继续听，在新信息使当前表达过时后及时打断，并保留已说内容、按新信息自然续接。当前已在有限文本、符号和短语音任务上验证部分交互。

**Online 首先指持续运行，不等同于 Online Learning。** 临时工作状态、经历记忆 M 与慢速 A 内化服务于这个目标，不替代它。研究允许修改乃至舍弃原有结构，具体机制是否保留由对照实验决定。

## 最新实验中的更正传播

通知将活动移到新房间，或更正房间所在的楼层。执行式查询读取当前版本的通知，联结「活动 → 房间 → 楼层」，判断两个活动是否同层，并保留所用通知的 ID。48 组合成留出案例使用新活动和新房间，每个评测阶段都换一种问法。[实验设计、数据与复现命令](experiments/coded_memory/schedule_correction/README.md)

| 方法 | 全部阶段答对 | 受影响问题在更正前后均答对 |
| --- | ---: | ---: |
| BM25 + FLAN-T5-small | 605 / 1,440 | 20 / 96 |
| 全部有效原文 + FLAN-T5-small | 613 / 1,440 | 23 / 96 |
| 执行式查询 | 1,440 / 1,440 | 96 / 96 |

执行式查询还识别了 96 / 96 次改变结论的冲突和 240 / 240 次证据不足。48 / 48 组撤销后恢复初始活跃记录。48 次软件文本输出回放均在更正提交后切换到新结论，旧版本继续提交的 token 数为零。结果适用于人工规定的日程语法和软件文本交互。[逐题结果](experiments/coded_memory/schedule_correction/new-question-answers.json.gz) · [输出事件](experiments/coded_memory/schedule_correction/new-question-streams.json.gz)

## 开放问答与离散知识代码研究

知识语言模型实验将概念元组编译成有版本的知识 K/V，复用 PBSLM 的文本连续状态，并在逐字节输出时附上事实来源。百万事实增长对照保留了原概念库，单次推理读取两条事实。真实文档上已分别测量标注输入和自动抽取输入。[知识语言模型](experiments/coded_memory/knowledge_lm/README.md)

概念级记忆用稳定义项 ID 保存关系。一个词可以对应多个义项，同义表达可以共享一个义项。文本候选保留语境、来源和图谱版本。概念关系可以递推，词义证据更正后会重新核验。中英消歧、量化检索和长时运行结果实时发布。[概念级知识库](experiments/coded_memory/concept_memory/README.md)

可写关系记忆已支持稳定实体 ID、分片内无损更新、关系递推、证据写回和撤销。实验从约 93.78 MB 的 Wikidata 底库逐枚举还原了 2,061 万条边。独立的软件双工测试验证了结构化更正可以修订输出中的答案。语言到关系边的泛化仍在单独测量。[关系记忆研究与持续进度](experiments/coded_memory/mutable_graph/README.md)

Natural Questions Open 和 TriviaQA 的联合验收目标采用小于 100M 参数的系统与外部知识库。此前开放问答实验仍未达到联合门槛，证据核验对照的认证覆盖率为 0%。[主验收协议](experiments/coded_memory/OPEN_QA_PROTOCOL.md) · [证据核验结果](experiments/coded_memory/evidence_sets/README.md) · [全部研究记录](experiments/coded_memory/README.md)

六小时权重内化实验比较固定宽度与逐阶段扩张的原生语言模型。最终闭卷直接事实为 126/128 和 127/128。让模型生成中间关系、增加独立训练组合，在留出的合成两跳题上提高了准确率。两组在真实开放问答留出题上仍未达到验收目标。[权重扩容报告、冻结数据和复现命令](experiments/coded_memory/dense_weight_growth/README.md)

从决策风险推导任意模型的泛化条件，说明训练信息何时能约束新目标、模型状态保留了多少信息，以及何时不存在可辨识的答案。比较篇给出测试风险的精确分解、样本覆盖的闭式解和跨任务比较条件。[泛化从何而来](docs/GENERALIZATION.md) · [什么决定泛化能力的高低](docs/GENERALIZATION_FACTORS.md)

资源受限的决策模型给出获取证据的价值、规划的收益，以及历史压缩对后续学习的影响。[什么决定模型解决新任务的能力](docs/INTELLIGENCE_AND_RESOURCES.md)

零空间约束的残差读出在受保护状态上保持旧输出，并允许逐轮增加神经权重。合成任务与原生 PBSLM 检查点均已做对照，报告记录保护范围、未见输入表现和旧文本回放的影响。[增量读出的推导与原型](docs/PROTECTED_RESIDUAL_GROWTH.md)

主十小时实验和既有文本模型的十小时续训均已完成。训练代码、数据来源和阶段结果已归档。[训练记录](experiments/coded_memory/training/README.md) · [已验证结果](experiments/coded_memory/CURRENT_FINDINGS.md)

## 并行状态模型

PBSLM 的新架构从随机权重训练。感知、内部计算、已交付输出和经验更新各自维护状态，彼此按版本协调。文本、环境音、画面和人声都有输入端口，文本、音频和图像可以独立交付。经过确认的经验通过误差更新写入快参数，支持审计和撤销。 [数学推导与并发语义](experiments/parallel_stream/DESIGN.md)

首轮受控留出中，模型正确暂停 70/70 次，拒收过期输出 160/160 次。符号改写回忆答对 384/384，关闭记忆后为 0/384。独立语音实验中，声学分类器识别了 96/96 个应完整输出的词，实验只覆盖“左、右”两个词的固定目标录音。语音暂停正确 12/30 次，另有 14 次误停。 [首轮结果、原始数据与语音样例](experiments/parallel_stream/initial/README.md)

新一轮实验从已落盘状态模型继续计时，计划新增十小时训练。原生双全工实验按音频播放完成更新表达状态。闭卷实验公开相同事实在未见问法上的准确率、覆盖率、错误率、压缩文件大小和实际峰值显存。 [当前研究](experiments/intrinsic/README.md) · [并行状态模型实验](experiments/parallel_stream/README.md)

## 早期独立模型与历史结果

此前的独立 PBSLM 使用自行训练的权重和分词器，在短片和录音中验证连续接收与输出、说话中暂停和续接。可下载 v0.2 权重、播放音频示例并复核对应的三路交互记录。 [Duplex 实验](experiments/duplex/README.md) · [研究预览 v0.2](https://github.com/JiedonG-get/PBSLM/releases/tag/pbs-duplex-preview-v0.2)

### 历史快照（2026-11-18）

已完成两项后续对照。在真实调度器的整句提交实验中，直接提示明确撤回为 0/12，结构化提示、带校验提交和固定模板均为 12/12。模板在修订时无需模型调用，初答仍由 Qwen 生成。在 72 道中文别名与状态检索留出题上，完整历史和 BM25 均正确 18 题，结构化状态正确 31 题，带回退正确 24 题。两种结构方案的总 token 均超过完整历史两倍，未达到预设继续门槛。两项实验均完成反序复跑。见[提交后纠正](experiments/continuous_online/POSTCOMMIT_CONTRACT_V1.md)和[别名检索对照](experiments/continuous_online/ALIAS_ONLINE_V1.md)。

2026-11-18 完成来源限定别名与地点三态记忆的 84 题独立留出对照。候选 `scoped` 为 31/84，超过最佳基线 27/84，且总生成 tokens 比完整历史少 74%，三项预注册门槛均通过。但有地点答案的 55 题中只答对 2 题、错误弃答 53 题；分数优势来自 29/29 未知题正确弃答，不能解释为有效地点检索提升。维护门控跳过了 158 条观察中的 128 条。完整结果、固定协议、冻结哈希和正反序原始记录见[来源限定别名记忆 v2 留出报告](experiments/continuous_online/ALIAS_SCOPED_V2_RESULTS.md)。该研究评估的是外部记忆系统，不是 PBSLM 权重或模型本体。

上一阶段固定 Qwen3-1.7B 的 144 题对照中，PBSLM 16 槽与等容量精确检索逐题一致，均答对 100 题。无界精确检索答对 132 题。槽位方案在容量保持与逻辑载荷上未达到继续投入门槛。该阶段的调度器在提交前阻止了旧回答，直接提示的提交后探针未产生显式撤回。见[有界工作状态对照](experiments/continuous_online/BOUNDED_ONLINE_V1.md)。

动态键实验中，标准差值快速状态改善了随机键绑定，仍受相似键和写入噪声影响。显式内容槽与保守写入也有容量和新信息接收代价。见[动态键阶段报告](docs/DYNAMIC_KEY_STAGE_REPORT.md)。

已经有可运行的异步调度骨架、真实 PBSLM 小模型推理接线，以及内部状态记忆的独立结构候选。**尚未形成一个可靠持续理解、流畅对话的完整模型，也没有证明 PBSLM 整体优于普通模型加检索。**

| 方向 | 已有证据 | 尚未证明 |
|---|---|---|
| 持续运行 | 输入与推理/输出交叠、过期输出隔离、打断与重规划、静默输入处理、背压与任务清理 | 语义级自然续连、模型自主说听、硬实时、音视频理解 |
| 内部工作状态 | 无原始历史查询的递归/分槽候选；选择性写入减少长期干扰 | 动态未知实体、可靠寻址、容量超限行为、语言状态泛化 |
| M→A 内化 | 关闭学生 M 后可学入教师给出的具体关联 | 稳定旧能力、广泛换表达/组合迁移、可靠选择与撤销内化 |
| 历史回退 | 已保存预测与实际观察字典的离线回放，记录拒答、命中与维护成本 | live 集成、可靠触发、总计算或延迟节省 |

这些证据来自不同实验副本。**运行器、符号状态模型、读出候选与原 PBSLM 主模型尚未统一整合**，不能把各自的成功拼成完整系统已完成的结论。

### 最重要的发现与失败

- 全部新输入都硬打断会造成输出饥饿；全部当背景又会产生过时断言。目前只有调用方声明或保守规则决定相关性，没有模型自主相关性保证。见[策略对照](experiments/continuous_online/ROUTING_COMPARISON.md)。
- 原 M→A 更新能学具体答案，但会遗忘，换问法表现有限；软教师并未自动解决。见[内化实验](experiments/consolidation/RESULTS.md)与[软教师对照](experiments/consolidation/SOFT_SHARED_CONTROL.md)。
- 已训练 E 特征在部分小任务中有用，但扩大到 128 个随机组合键后，原高分没有直接扩展。见[多批内化](experiments/consolidation/SEQUENTIAL_RANDOM_E.md)与[容量负结果](experiments/consolidation/PAIR_CAPACITY.md)。
- 同为 96 个状态浮点数，学习型分槽在 384 步均匀符号流中约 97%；但连续 8,192 次更新单一热实体后，冷记录均值降至约 18.2%。短流高分不是长期保持保证。见[分槽对照](experiments/recurrent_state/SLOTTED_CONTROL.md)与[长流失败](experiments/recurrent_state/SKEW_RETENTION.md)。
- 匹配稀疏写入训练改善了偏斜流保持，但寻址碰撞仍失败。状态大小相同不等于参数、计算或接口辅助完全相同。见[匹配训练与残余失败](experiments/recurrent_state/SPARSE_MATCHED_TRAINING.md)。
- 有足够显式槽位时，普通最新值字典是很强的基线；回退实验的高分不能解释为神经模型已经解决记忆。字典仍维护全部写入，尚无整体省算力证据。见[字典基线](experiments/retrieval_baseline/RESULTS.md)与[回退回放](experiments/recurrent_state/FALLBACK_REPLAY.md)。

阶段结论集中见[内部状态优先报告](docs/INTERNAL_STATE_STAGE_REPORT.md)。具体数值以各实验的配置、来源哈希、原始结果和限制说明为准；不同任务的百分比不能直接横向比较。

## 快速体验持续运行原型

从仓库根目录安装依赖：

```bash
pip install torch numpy tokenizers
```

无需 checkpoint 的规则参考后端：

```bash
python -m runtime.online_cli --backend reference
```

逐行输入示例：

```text
/listen 甲号设备的颜色是红。
甲号设备的颜色是什么？
把甲号设备的颜色更新为绿。
/interrupt
/resume
/quit
```

`/listen` 接收并处理但不要求说话；`/interrupt` 阻止后续旧输出提交；`/resume` 按当前输入与已提交前缀重规划。**这是逐行终端，不是实时语音系统。** `/wait` 是测试/管道用屏障，普通交互无需使用。

| 后端 | 实际内容 | 依赖 |
|---|---|---|
| `reference` | 精确句法、符号状态、规则表达 | 不需要模型文件 |
| `reader` | 固定小 GRU 提取、符号状态、规则表达 | 本地 reader 权重 |
| `pbslm-query` | 真实固定 PBSLM 推理，单 token 颜色回答 | 本地文本模型权重 |

后两者需要本地研究 checkpoint，仓库不包含权重。**所有后端都不是通用聊天机器人**；规则表达不能当作神经生成能力，reader 也已知会误接受某些否定/不确定陈述。完整命令与限制见[终端说明](runtime/ONLINE_CLI.md)。

## 原始架构与当前候选

原始 PBSLMv2 包括：

- **BlockBank**：独立权重的并行块池，探索激活计算与参数容量的关系。
- **A/C 双路径**：A 可读取 M，C 不读取 M。在线实验中冻结的 C 是稳定参照；C 不变不等于 A 不遗忘，一致性也不等于正确性。
- **E 与 M**：E 产生键表示，每个 E 对应关联矩阵 M。现有累加写入会干扰，覆盖/撤销需明确机制。
- **InfoFlow**：活跃块间的信息交换与一致性信号。
- **连续向量输出与 PerturbField**：向量预测、码本解码和扰动控制。其总体收益尚未被严格证明。

v2.1 是单路径语言 baseline；v2 的 `use_sample_masks=True` 是可选独立逐样本 A/C 路径，默认仍保留 legacy 行为。实现、历史设计和未来设想不能混为一谈。见[架构总览](docs/MASTER.md)、[masked 路径验证](experiments/o1_5/GPT_VERIFICATION_REPORT.md)与[历史 Online 设计](docs/ONLINE.md)。

后来新增的冻结特征读出、累计/可撤销约束、低秩统计、全局/分槽状态等，均为**独立研究候选**，没有统一替换生产模型。它们不都属于原 A/M 参数，也不都属于参数内知识。见[结构假设](docs/ARCHITECTURE_HYPOTHESES.md)与[工作记忆角色设计](docs/WORKING_MEMORY_ROLE_DESIGN.md)。

## 实验入口与证据

| 问题 | 报告 |
|---|---|
| 语言基础与上下文利用 | [Phase 1](experiments/phase1/PHASE1_RESULTS.md)、[固定 held-out 重评](experiments/phase1_1/PHASE1_1_1_RESULTS.md) |
| A 适应、遗忘与回放 | [持续适应](experiments/continual_associations/RESULTS.md) |
| M 读出与持续干扰 | [随机映射记忆](experiments/episodic_memory/RESULTS.md)、[持久记忆](experiments/persistent_memory/RESULTS.md) |
| 中文表面迁移与错误抽取 | [文本事实](experiments/text_facts/RESULTS.md)、[新问法](experiments/text_surfaces/RESULTS.md)、[事实候选](experiments/fact_reader/RESULTS.md)、[校准失败](experiments/fact_reader/CALIBRATION.md) |
| 持续运行与状态处理 | [异步运行](experiments/continuous_online/RESULTS.md)、[独立输入处理](experiments/continuous_online/CONTINUOUS_STATE.md)、[过载](experiments/continuous_online/OVERLOAD.md) |
| 固定语言后端与连续文本 | [提交后纠正](experiments/continuous_online/POSTCOMMIT_CONTRACT_V1.md)、[别名检索](experiments/continuous_online/ALIAS_ONLINE_V1.md)、[有界工作状态对照](experiments/continuous_online/BOUNDED_ONLINE_V1.md)、[Qwen3 调度烟测与四种记忆快照对照](experiments/continuous_online/CONTINUOUS_MEMORY_V1.md) |
| 更正传播、冲突与撤销 | [日程推理留出实验](experiments/coded_memory/schedule_correction/README.md) |
| 特征、约束与泛化 | [冻结 E 读出](experiments/consolidation/FEATURE_READOUT.md)、[同损失历史对照](experiments/consolidation/SAME_LOSS_HISTORY.md)、[压缩](experiments/consolidation/RANK_COMPRESSION.md)、[布局迁移](experiments/consolidation/LAYOUT_ROBUSTNESS.md) |
| 内部状态候选与失败 | [递归全局状态](experiments/recurrent_state/RESULTS.md)、[分槽状态](experiments/recurrent_state/SLOTTED_CONTROL.md)、[8192 次热写衰减](experiments/recurrent_state/SKEW_RETENTION.md)、[写门控与碰撞](experiments/recurrent_state/SPARSE_MATCHED_TRAINING.md)、[随机连续键与拒答回退](experiments/recurrent_state/CONTINUOUS_KEYS.md)、[离线字典回退回放](experiments/recurrent_state/FALLBACK_REPLAY.md) |

运行完整实现回归：

```bash
python -m unittest discover -s tests -v
```

测试验证实现契约，不代表模型能力。全仓库测试日志与后续定向测试分开保存；不把不同提交的测试数量当作同一次运行结果。大多数机制实验可很小，但语言能力、规模迁移和长期交互仍需要更高层次验证。

## 语言 baseline 与历史训练

Phase 1 A1/A2 是单路径、自回归 teacher forcing、sampled-negative InfoNCE 训练，使用自训 BPE 16k 与 zhwiki 语料。固定 held-out 评估显示低频/稀有词薄弱，长前缀利用尚未证明。因此当前 checkpoint 的语言质量不能支撑通用对话或电影理解验收。

原实验指标和混杂说明保留在上述 Phase 1 报告，不用后续小任务成绩替代。历史训练入口：

```bash
python -m training.train_v21 --config configs/formal_a1.json
python -m training.train_v21 --config configs/formal_a2.json
```

仓库不含训练语料二进制；准备数据与配置前先阅读[历史实验计划](docs/EXPERIMENT_PLAN.md)和[数据/产物策略](docs/REPO_LAYOUT.md)。**训练 baseline 不是启动持续交互入口所必需的步骤。** 不要覆盖既有 tokenizer 或历史结果来复现实验；新运行使用独立输出目录。

## 仓库导航

```text
models/       原 PBSLM 与独立结构候选
runtime/      同步会话、异步持续运行、终端入口与状态策略
training/     历史与现有训练入口
evaluation/   受控实验、回放、评分与来源记录
experiments/  配置、原始结果、日志和逐实验限制
docs/         架构、阶段报告、研究设计与验收边界
tests/        模型隔离、状态与运行协议回归
tokenizer/    自训 BPE tokenizer
```

Git 中保存配置、源码、结果、权重哈希与环境记录。可公开的权重通过 GitHub Releases 发布。部分运行只保存了汇总，部分有逐事件预测；可复核范围以对应报告为准。历史文档可能描述旧优先级或未来设计，当前主线以[Online 目标澄清](docs/CONTINUOUS_ONLINE_PRIORITY.md)为准。

## 下一阶段

当前最重要的工作不是继续在已知 8 ID 上追满分，而是：

1. 动态/未知身份的可靠寻址、选择性写入、有效性与撤销，明确容量不足时的拒答或回退。
2. 将工作状态候选接入主模型与持续运行器，避免用规则状态机代替神经理解。
3. 使用有基本语言能力的模型和独立连续事件集，分别评价状态正确、语义续连、误/漏打断与表达进展。
4. 实际计量状态优先方案的维护、检索、延迟与总资源成本，验证是否真的省计算。
5. 可靠经验经可审计、版本化的慢更新进入 A，并检验旧能力与错误撤销。

**项目仍处于研究阶段。** 没有实时电影理解、通用语言持续学习或架构优越性的结论。正结果决定哪些假设值得继续，负结果决定哪里必须改；若简单检索或状态方案更可靠，就保留简单方案。
