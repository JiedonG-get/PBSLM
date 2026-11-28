# 持续交互与在线 LoRA

本目录记录 Qwen3-1.7B 固定底座上的持续调度、显式反馈学习及撤销。持续调度预检在旧推理进行时送入更正，并检查最终提交的回答。学习实验只接收应用显式确认的反馈，来源字段由调用方填写。

在线学习只训练最后四层的 LoRA 权重。反馈重复投递按事件 ID 幂等处理。每个槽采用最近收到且尚未撤销的反馈。撤销可恢复同槽上一条有效反馈，同时保留其余槽的反馈。适配器从固定种子和当前有效反馈重建。SQLite 在同一事务中提交当前权重、版本、哈希和反馈凭据，训练异常时恢复旧权重。使用同一模型对象的推理与训练由同一个会话串行执行。

## 复现

实验使用 PyTorch 2.7.1+cu118、Transformers 4.57.3、PEFT 0.18.0、Tesla T4 和 FP16。启动前准备本地 Qwen3-1.7B 权重目录。运行结果记录模型文件的 SHA-256、代码版本和实验参数。

    python -m evaluation.qwen_online_learning_smoke --model-dir /path/to/Qwen3-1.7B --output tmp/learning-smoke.json
    python -m evaluation.online_learning_compare --model-dir /path/to/Qwen3-1.7B --output tmp/learning-dev.json

## 交互入口

    python -m runtime.continual_chat_cli --model-dir /path/to/Qwen3-1.7B \
      --database tmp/learning-session.sqlite3 --trace tmp/learning-session.json

普通输入由同一固定底座决定回应、静默或纠正。明确反馈通过命令提交，实验用数据库可在重启后继续使用。

隔离模式下，普通问句无需预先指定槽位。提交明确反馈后，冻结路由器比较当前问句和各事实的登记问句。匹配更新槽时更正，匹配其他槽时继续听，未能定位时暂停旧回答。完全撤销的槽也参与本次匹配，以便撤回已说内容。匹配提示不含反馈值。

    /feedback {"event_id":"notice-1","slot":"ferry","question":"Where does the Bellglass ferry board?","answer":"Copper Quay","source":"confirmed schedule"}
    /ask {"text":"Where will the Bellglass ferry board?","slot":"ferry"}
    /wait
    /feedback {"event_id":"notice-2","slot":"ferry","question":"Where does the Bellglass ferry board?","answer":"Juniper Pier","source":"updated schedule"}
    /wait
    /revoke {"event_id":"undo-2","target_id":"notice-2","source":"confirmed revocation"}
    /wait
    /quit

路由、更新和推理在同一模型工作线程串行。输入继续进入队列，待定输入会暂缓提交。确认相关更新时，运行器通过版本栅栏拒绝旧生成。普通文本更正由固定模型比较最近一次实际提交的答案和当前答案。显式反馈更正以有效的账本值为准，同时保留 LoRA 原始回答；没有替代值时明确撤回。每次生成以完整短答提交。普通文字进入短期上下文，明确反馈才触发 LoRA。已知槽的反馈按槽匹配，未关联槽的参数变化会保守中断，后续可再次提问。关闭进程前需等待串行工作结束。

开发流包含英语与中文的全新事实、有效更正、错误反馈、撤销和无关的后续写入。固定模型通过显式状态或 BM25 获得当时有效的同一组反馈；LoRA 组的询问没有事实提示。空适配器组和两个固定组均禁用 LoRA。训练问句与评估问句分开，评分标签不会交给推理或训练入口。正确率按用途拆开，原始回答保留格式偏差，另记训练步数、推理 token、耗时和显存。

显式状态与 BM25 的存储字节数统计序列化反馈历史，LoRA 统计包含当前权重的 SQLite 文件大小。各组共享已加载的底座和初始化适配器，显存统计为对应运行期间 PyTorch 的进程峰值分配量。两个开发流用于检查行为和寻找问题。异步交互质量与独立留出验证另行进行。

[留出学习协议](HOLDOUT_V1_PROTOCOL.md)及[双序结果](HOLDOUT_V1_RESULTS.md)记录了共享 LoRA 的新事实学习和撤销效果，以及旧能力保持未达门槛的结果。

## 按事实隔离的 LoRA

\`--adaptation scoped\` 为每个有效反馈槽保存独立的 LoRA 权重，共用同一底座与 GPU 上的适配器。冻结底座根据问题文本选择适配器，路由提示只包含候选问句。未选中槽时，固定底座直接回答。每次反馈只重训发生变化的槽，撤销时重训重新生效的旧槽，其他活跃槽的权重保持不变。共享模式和隔离模式分别使用自己的数据库。

下列开发对照中，\`routed_state\` 和 \`scoped_lora\` 使用相同的底座。对每个候选问句，冻结底座给“相同事实”与“不同实体或属性”两个答案计算下一词 logit 差值，选最明确的正分候选。前者把选中的事实放入固定底座的上下文，后者加载选中的 LoRA 并从权重生成。资源记录包含所有路由比较的输入 token、模型调用、推理耗时和更新成本。

    python -m evaluation.online_learning_compare --model-dir /path/to/Qwen3-1.7B \
      --arms explicit_state lora routed_state scoped_lora --output tmp/scoped-dev.json

[路由开发对照](ROUTING_DEVELOPMENT.md)记录列表和逐对打分的结果。[隔离 LoRA 留出协议](SCOPED_HOLDOUT_V2_PROTOCOL.md)冻结新的样本、路由标签及比较配置。[留出结果](SCOPED_HOLDOUT_V2_RESULTS.md)报告已保住的旧能力，以及新知识与撤销恢复的缺口。

## 可打断的实时文本

终端加 `--stream-answers` 会在 Qwen 解码期间交付文本片段，支持 `/interrupt` 和 `/resume`。打断后，下一次解码步检查停止信号；恢复请求包含本轮已经提交的文本。新输入等待相关性判断期间暂停交付，普通文本的路由仍与解码共用串行模型线程。正式更正仍按整条短答提交。

    python -m evaluation.qwen_stream_interrupt_smoke --model-dir /path/to/Qwen3-1.7B \
      --output tmp/stream-interrupt.json

[T4 流式打断预检](T4_STREAM_INTERRUPT_RESULTS.md)包含两个适配器模式下的原始时序、解码状态和已提交文本。

[流式恢复中的解码前缀](T4_STREAM_PREFILL_RESULTS.md)对比了同一场景加入实际解码前缀前后的输出。

[持续交互与在线更新留出协议](TIMED_FEEDBACK_PROTOCOL.md)冻结实时输入和在线更新的混合对照。

[持续交互与在线更新留出结果](TIMED_FEEDBACK_RESULTS.md)记录两组的打断、撤销恢复、自主说听和普通更正结果，以及独立进程反序复跑。

[普通文本路由诊断](DIALOGUE_ROUTING_RESULTS.md)报告通知、直接请求和传闻上的漏判与误更正。

[冻结底座上的监督分类探针](FROZEN_DIALOGUE_PROBE_RESULTS.md)与生成式提示作了独立对照。

[配对难例的路由对照](DIALOGUE_CONTRAST_RESULTS.md)记录新留出集上的开口、静默和误更正。

[路由训练样本量对照](DIALOGUE_CONTRAST_SCALE_RESULTS.md)报告五档训练规模的验证与测试结果，以及仍未达标的静默召回。

[Qwen3 底座规模对照](QWEN_SCALE_RESULTS.md)保存已核验的 4B 结果及同协议的 1.7B 对照。
