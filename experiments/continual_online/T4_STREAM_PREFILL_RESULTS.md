# 流式恢复中的解码前缀

在上一轮 T4 烟测中，恢复提示已经包含先前交付的编号，模型仍从编号 1 重复开始。本次在更新后的提示之后，将实际交付的文字作为助手解码前缀。后续片段进入同一版本提交栅栏，保留连接处由模型生成的空格。

共享和隔离两种模式都在同一 Qwen3-1.7B FP16 流式烟测上复跑。两次的打断位置仍是第一个可见编号。普通输入的相关性判断、广泛的语义续接和在线更新下的混合时序需要另外验证。

| 模式 | 旧输出开头 | 新输出开头 | 停止时已解码 token | 新解码首片段 |
| --- | --- | --- | ---: | ---: |
| scoped | 1. 1. Chisel - A tool used for cutting and shaping wood, often for car | 1.  Chisel - A tool used for carving and shaping wood.   2.  Saw - A t | 3 | 53.5 ms |
| shared | 1. 1. Chisel - A tool used for cutting and shaping wood, often for car | 1.  Chisel - A tool used for carving and shaping wood.   2.  Saw - A t | 3 | 54.9 ms |

[隔离模式原始记录](t4_stream_prefill_scoped.json) · [共享模式原始记录](t4_stream_prefill_shared.json)
