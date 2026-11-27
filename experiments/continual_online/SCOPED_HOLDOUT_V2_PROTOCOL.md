# 隔离 LoRA 留出协议 v2

冻结八条新合成流，英语和中文各四条，实体、值和问题与开发集及第一版留出集分开。每条流经过学习、更正、错误反馈、选择性撤回和最终撤回，保留同主题不同属性的干扰事实、另一实体的新事实及两道前后配对的旧能力题。查询问句与训练问句完全分开。离线评分字段不向推理、训练和路由开放。

使用同一 Qwen3-1.7B FP16 底座和相同事件顺序，贪心非思考解码，上限 20 token。比较固定无记忆、显式状态、BM25 前两条、共享 LoRA、逐对路由的显式状态和逐对路由的隔离 LoRA。LoRA 末四层、秩 8、8 个 epoch、学习率 0.001、随机种子 7。逐对路由使用冻结模型比较 A/B 首 token，只接收两道问题，选择唯一正分最高项。先跑正序，再在独立进程反序复跑。

对每道查询同时报告严格匹配和预先写定的内容匹配。路由另记本应命中时的正确选槽、漏选和误选，以及本应回退时选错槽的次数。错误反馈生效时，路由参考为当时可读槽的最新版本，答案参考仍为正确值。撤销后输出错误值与撤销后仍答错分别计量。

沿用第一版的核心门槛。新知识和撤销后恢复各至少 6/8，旧能力至少有 12 道题起初答对，且保住其中 75%。给出同路由显式状态的配对结果，报告总推理和训练 token、查询延迟、更新耗时、适配器载荷、SQLite 文件大小和显存。这里逐步等待更新结束，实际输入重叠时序另用持续交互实验验证。

    python -m evaluation.online_learning_compare --model-dir /path/to/Qwen3-1.7B \
      --fixtures evaluation/fixtures/online_learning_scoped_holdout_v2.json \
      --arms frozen explicit_state bm25 lora routed_state scoped_lora --router pairwise \
      --output tmp/scoped-holdout-v2.json
    python -m evaluation.score_scoped_holdout \
      --fixtures evaluation/fixtures/online_learning_scoped_holdout_v2.json \
      --predictions tmp/scoped-holdout-v2.json
