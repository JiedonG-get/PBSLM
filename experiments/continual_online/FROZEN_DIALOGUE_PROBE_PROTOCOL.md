# 冻结底座的说听分类探针

使用开发集的 32 个标注样本，按当前问句分组留一验证。只从 Qwen3-1.7B 提取输入结束处的隐状态。冻结底座，在中间层和末层比较三个固定的岭回归正则系数。用各动作平均召回率选配置，同分时优先误更正较少的配置。测试输入不包含路线或更正值的参考标签。

发布过结果的 64 条诊断输入用于探索泛化。该对照只测选择开口、改口或静默，不测取值、实际提交或独立留出上的最终效果。

    python -m evaluation.frozen_dialogue_probe --model-dir /path/to/Qwen3-1.7B \
      --output tmp/frozen-dialogue-probe.json
