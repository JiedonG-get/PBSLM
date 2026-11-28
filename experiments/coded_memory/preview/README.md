# 离散知识代码研究预览 v0.1

本预览提供中途模型、百万实体知识代码、语音停止检测和实际 PCM 回放。主实验十小时训练仍在进行，模型取自验证选择的第 41,000 步。

## 模型与证据

- 字节地址读出器有 41,542 个参数，文件为 170,339 字节。
- 知识文件包含 1,048,576 个实体、每实体两个十六值属性及区域和有效位，文件为 1,011,361 字节。它采用程序、残差和分页压缩。
- 真人短命令停止检测器约 1.35 MB，独立说话人测试识别 53/63 次停止，441 条其他命令误停 6 次。
- 12 条持续回放记录了 85 次 PCM 播放期间的输入，更正和撤销最终恢复 12/12，过期音频块启动为零。

## 运行

从 research/coded-memory 分支安装 torch、numpy 和 tokenizers。音频输出需要本地 eSpeak NG，麦克风和扬声器需要 sounddevice 与 PortAudio。

```bash
python -m runtime.coded_cli --checkpoint address-reader.pt \
  --knowledge knowledge-1048576.cdm --memory session.sqlite3 \
  --calibration reader-calibration.json --acoustic streaming-stop.pt \
  --voice-wav output.wav --trace events.json
```

逐行输入可试下列问句，`/wait` 等待本轮文本处理，`/interrupt` 暂停，`/resume` 恢复。语音文件可通过 `--voice-file` 进入同一输入调度。

```text
At S0000001 within R03, which colour code was recorded?
/wait
/feedback {"event_id":"example-1","slot":"S1-R3-0","question":"What is the colour of S0000001 in R03?","answer":"7","source":"verified-example"}
/wait
What is the colour of S0000001 in R03?
/wait
/revoke {"event_id":"example-undo","target_id":"example-1","source":"verified-example"}
/wait
```

## 研究范围

当前语言接口使用显式身份、区域和有限属性词，回答采用确定性短语和本地语音渲染。新代码与来源审计增长的成本均需计入。独立随机事实、规则外例外和语言分布变化已公开对应实验。开放语言理解与开放语音需要继续验证。

研究设计、数据生成器、来源哈希与原始记录位于 experiments/coded_memory。全部下载文件可用 SHA256SUMS 校验。
