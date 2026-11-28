# 并行状态模型实验

PBSLM 的新主干从随机权重训练。一次交互可以继续吸收文本、环境音、画面和人声，同时推进内部状态或提交任意输出端口。确认的经历经误差更新写入可回滚的记忆参数。 [状态方程与并发语义](DESIGN.md)

| 证据 | 内容 |
| --- | --- |
| [首轮结果](initial/README.md) | 受控交互与暂停、符号改写回忆、音频编解码和短词输出 |
| [空闲状态演化](IDLE_DYNAMICS.md) | 受控交互动作、恢复与误输出的配对比较 |
| [双语改写回忆](LANGUAGE_MEMORY_RESULTS.md) | 未见实体和句式上的候选编号、冲突与弃答 |
| [十小时预训练进度](STATUS.md) | 实际运行时间、训练步数和当前文本验证指标 |
| [JSON 状态](pretraining-progress.json) · [训练指标](pretraining-metrics.jsonl) | 可复核的中途数据及其来源 |

首轮结果来自独立的小型联合模型和短时文本迁移对照。十小时实验结束后，按预训练检查点和联合评测的哈希核验并归档最终结果。首轮的两个生成词依赖固定目标录音，符号查找使用两个不同查询标记。开放语音、影片理解和跨表述回忆仍待验证。

## 复现入口

准备与 Duplex 共用的分词器及双语语料，然后运行以下入口。发布的训练配置、原始指标和音频示例见对应实验。 [语料来源与哈希](../duplex/README.md)

```bash
python -m training.train_duplex_text --architecture parallel --corpus <corpus-dir> \
  --output <text-run> --steps 30000 --minimum-seconds 36000 --eval-every 1500 \
  --report-every 250 --snapshot 750 2500 10000 30000 --seed 1611

python -m training.train_parallel_stream --tokenizer tokenizer/duplex_bpe8k.json \
  --output <controller-run> --width 96 --depth 3 --steps 3200 --batch 32 \
  --seed 277 --feedback-fraction .8

python -m evaluation.eval_parallel_runtime --checkpoint <controller-run>/checkpoint.pt \
  --tokenizer tokenizer/duplex_bpe8k.json --output <evaluation-dir> --device cpu
```
