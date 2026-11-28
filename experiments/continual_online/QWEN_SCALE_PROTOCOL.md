# Qwen3 底座规模对照

在同一台 Tesla T4 上使用 FP16 比较 Qwen3-1.7B 和 Qwen3-4B。两个底座沿用原有事件、反馈、路由和评分。4B 来自 ModelScope 的固定提交 2c54d5a09e7e92d4f5126b92a5a457448c9593e6，加载前按来源清单逐个验证文件哈希。 [ModelScope 固定版本及文件清单](qwen4b_modelscope_manifest.json)

按顺序运行流式打断预检、双序实时反馈、88 条普通文本路由测试、双序隔离 LoRA 留出对照。固定训练末四层、LoRA 秩 8、8 个 epoch、随机种子 7 和学习率 0.001。两种规模各自保留相同底座的固定检索或显式状态对照。1.7B 对应记录见 [流式恢复](T4_STREAM_PREFILL_RESULTS.md)、[实时反馈](TIMED_FEEDBACK_RESULTS.md)、[匹配路由](DIALOGUE_CONTRAST_RESULTS.md) 和 [隔离 LoRA](SCOPED_HOLDOUT_V2_RESULTS.md)。

本轮复用既有评估集合，测量模型规模变化及资源需求。原判分规则不随 4B 结果调整。分别报告首片段和续接时间、过期提交、中断及撤回、原始模型回答、开口与静默、训练与推理成本、PyTorch 峰值显存。流式行为检查未通过时保留原始记录并继续其余实验。

    python -m evaluation.qwen_scale_campaign \
      --model-dir /path/to/Qwen3-4B \
      --output-dir /path/to/new/run-directory

在固定代码的干净独立工作树运行。输出目录放在工作树之外，保留每阶段的日志、结果和状态。下载器验证完全部文件才写入 source-manifest.json，实验也会独立重算哈希。
