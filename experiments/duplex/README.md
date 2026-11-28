# 独立 PBSLM 的持续交互实验

第一阶段从随机初始化训练词元嵌入、因果注意力和并行递归状态。每层在固定窗口内看细节，并在窗口之外保留固定大小、具有多种衰减尺度的状态。编码器、输出词表、说听动作头都属于 PBSLM。语言训练使用自行训练的 8,192 项中英字节 BPE。

语料由 WikiText-103 raw v1 的英文分片和 Wikimedia 中文维基分片组成。英语沿用官方切分，中文按文章 ID 哈希切分。分词器仅使用两个语言的训练分区，训练采样内保持两种语言等量。每种语言最多 6,000 万个训练词元。清单记录原始源文件及每个词元分区的哈希。词元化使用 pyarrow 20.0.0、tokenizers 0.22.2 与 numpy。语料只保存于实验机器，维基百科来源与许可见数据卡。 [WikiText 数据卡](https://huggingface.co/datasets/Salesforce/wikitext) · [Wikimedia Wikipedia 数据卡](https://huggingface.co/datasets/wikimedia/wikipedia)

    python -m scripts.data.prepare_duplex_text --sources /path/to/sources.json --output /path/to/tokens
    python -m training.train_duplex_text --corpus /path/to/tokens --output /path/to/text-run

[语料清单](text_corpus_v1.json)顶层的 `sources` 可直接交给语料准备脚本。先按各行的 `url` 下载到同目录的 `file`，脚本会验证 `sha256`。仓库同时提供训练使用的 [BPE 分词器](../../tokenizer/duplex_bpe8k.json)。

后续训练使用按时序交错的输入、内部状态更新、说听动作和已交付文本，分别评估主动开口、静默、相关输入到达时的打断和纠正，以及已有前缀的续接。使用自行编码的 RGB 帧和音频波形作为额外输入。第一轮交互验收采用受控中英语料和合成音画流。

## 运行与留出回放

PyTorch、numpy 和 tokenizers 即可运行文本。读本地视频或音频需要 PyAV。模型终端接收逐行文本，可在播放媒体同时输入。每个事件进入同一模型状态。播放读取 RGB 像素和单声道波形。终端实时打印模型的文本片段。

    python -m runtime.duplex_cli --checkpoint /path/to/interaction/checkpoint.pt \
      --language zh --media /path/to/clip.mp4 --trace /path/to/clip-events.json

在解码之间模型会更新一次内部状态，训练和回放均使用每六个已交付词元的节奏。测试留出同一模型取消这些步骤的对照。终端的 `/interrupt` 和 `/resume` 分别显式暂停和续接，`/tick` 让模型在没有新内容时作一次决策。可用 `--idle-seconds` 定时送入该事件。

读取声音命令时直接将真人录音分成四个 4,096 样本窗口。训练、验证和测试按说话人 ID 切分。样本来自 [TensorFlow Mini Speech Commands](https://www.tensorflow.org/tutorials/audio/simple_audio)，原始数据说明和许可见 [Google Speech Commands](https://research.google/blog/launching-the-speech-commands-dataset/)。

    curl -fL https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip \
      -o /path/to/mini_speech_commands.zip
    python -m training.train_duplex_interaction --base /path/to/text-run/checkpoint.pt \
      --tokenizer /path/to/text-run/tokenizer.json --corpus /path/to/tokens \
      --output /path/to/interaction --diversified --copy --speech /path/to/mini_speech_commands.zip
    python -m evaluation.duplex_replay --checkpoint /path/to/interaction/checkpoint.pt \
      --tokenizer /path/to/text-run/tokenizer.json --output /path/to/replay.json

命令行可打开 `--memory /path/to/session.sqlite3`，用 `/feedback {"event_id":"event-1","slot":"location","question":"Where is pickup?","answer":"Birch Arcade","source":"verified"}` 更新。用 `/revoke {"event_id":"event-2","target_id":"event-1","source":"verified"}` 撤销。该辅助读出只在回答期间使用，原模型仍处理说听和打断。

六小时运行从持续预训练开始，达到 21,600 秒后，后续流程从终态权重训练交互、运行留出及消融、校验报告归属。可用 `python -m evaluation.duplex_campaign --help` 查看入口。受测交互包括中英分片、相关通知、无关片段、显式打断、续接、画面变化、合成声音和真人短命令。

[初轮留出结果](PILOT_RESULTS.md)包含原生模型的配对生成实验、模态和内部步骤消融、真人短命令与辅助记忆。
