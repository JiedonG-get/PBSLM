# 独立 PBSLM 的持续交互实验

研究预览 v0.2 提供可运行权重、实际文件回放的语音和记录。 [下载 PBSLM Duplex v0.2](https://github.com/JiedonG-get/PBSLM/releases/tag/pbs-duplex-preview-v0.2)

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

[六小时文本预训练](SIX_HOUR_TEXT_STAGE.md)提供已核验的配置、检查点哈希和留出数据。

[初轮留出结果](PILOT_RESULTS.md)包含原生模型的配对生成实验、模态和内部步骤消融、真人短命令与辅助记忆。

## 同时看、说、听

将电影画面和原声传入 PBSLM，同时开启近场麦克风输入与流式语音输出。画面、电影原声和人声在输入时钟汇合，保留各自的来源。eSpeak NG 将短文本片段转换为 PCM。模型切换到新一段发言或选择暂停后，播放器会丢弃旧发言中尚未送出的音频块。

    python -m runtime.duplex_cli --checkpoint /path/to/interaction/checkpoint.pt \
      --media /path/to/clip.mp4 --microphone --speak \
      --initial 'Watch with me and keep describing what you see. Pause when I say stop.' \
      --trace /path/to/duplex-events.json

本地麦克风和扬声器模式使用 PortAudio 和 python-sounddevice。可通过 `--voice-file` 输入独立人声轨，通过 `--voice-wav` 保存按实际采样时钟输出的音频。影片和人声文件可以并行输入，终端保持可用。使用耳机可以避免话筒录入刚播放的语音。

训练参数 `--spoken-interruptions --triple-train 360 --triple-validation 24 --learned-thoughts` 启用同期人声和画面、语音暂停和模型自身控制的内部步骤。三路留出回放提供 `mask_voice`、`mask_frames` 对照。真实输出时序回放会生成 PCM，并以采样时钟记录人声或画面抵达时是否有声波正在输出。回放中的视频任务依然是受控图形，人声来自留出的真人短命令。

[三路同时运行的首轮结果](TRIPLE_PILOT_RESULTS.md)包含事件回放、置零消融，以及按音频采样时钟的逐块记录。

[模型和运行时架构](ARCHITECTURE.md)说明因果状态、感知读出、输出时钟和记忆读出的分工。

[固定输入时钟对照](FIXED_CLOCK_RESULTS.md)按持续的音画时钟复核并行行为，并记录滚动音频能否单独支持暂停。

[独立声学与视觉留出结果](NATIVE_SENSOR_RESULTS.md)记录固定音频时钟、真人视频以及单会话一小时的实验。

[语音询问画面留出结果](SPOKEN_VIEW_RESULTS.md)比较遮蔽语音或画面时的回答，并报告固定时钟下实际说出的结果。

[配对视听与多帧视觉留出结果](PAIRED_AND_VIDEO_RESULTS.md)考察同一画面换语音、同一语音换画面，以及真人动作视频。

[音频节奏与真实影片](PLAYBACK_PACING_RESULTS.md)记录播放缓冲对生成的影响，以及标准影片片段的早期结果。

[回答状态对照](RESPONSE_CONTEXT_RESULTS.md)检验在画面和人声继续进入时保留每次回答的初始状态是否改善说出的事实。

[画面的左右表示](VISUAL_COLUMNS_RESULTS.md)比较同一模型在听到方位指令后能否说出画面中相应位置的颜色。

[自身语音混入麦克风的暂停结果](MICROPHONE_PLAYBACK_RESULTS.md)提供三个音量条件的配对回放和音频时序。
