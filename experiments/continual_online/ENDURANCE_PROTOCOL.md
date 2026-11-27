# 持续运行耐久对照

使用固定 Qwen3-1.7B FP16 与同底座的 BM25、隔离 LoRA。每组维持一个长会话和一个独立 SQLite 账本，在同一 GPU 上交替执行同一事件流。输入由已经发表的六条合成流循环生成，交替调换新旧值，独立事实跨轮保留。新的反馈在原问题工作线程进入推理时投递，其后验证静默、错误反馈生效、撤销恢复、普通问答和其他已保留事实。每完成一轮六个场景，增加真实流式打断与续接。

默认持续执行 36,000 秒。计时从模型载入之后开始，实验一直发出实际问答、训练和撤销请求。保留变化版本、过期片段数量、保留上下文长度、延迟、推理与训练 token、SQLite 占用、进程内存和 PyTorch 峰值显存。完成后重新打开每个账本，验证哈希链并用持久化模型作答。重复流用于耐久性和资源分析，独立留出质量见其他实验。

在干净的固定工作树中运行，并指定工作树之外的新输出目录。调试时可用 --pair-limit 只跑少量配对，该结果不会满足十小时的耐久运行。

    python -m evaluation.continual_online_endurance --model-dir /path/to/Qwen3-1.7B \
      --output-dir /path/to/new/endurance-run

核验命令可在运行中读取已经完成的配对，按原记录重新汇总延迟、错误数量和续接结果。加上 --require-finished 时，还要求达到十小时及指定运行时长，核对终态汇总、固定源码、两个 SQLite 账本的哈希链、有效反馈和重开后的回答记录。

    python -m evaluation.audit_continual_online_endurance /path/to/endurance-run
    python -m evaluation.audit_continual_online_endurance /path/to/endurance-run --require-finished
