# 独立 PBSLM 的持续交互实验

第一阶段从随机初始化训练词元嵌入、因果注意力和并行递归状态。每层在固定窗口内看细节，并在窗口之外保留固定大小、具有多种衰减尺度的状态。编码器、输出词表、说听动作头都属于 PBSLM。语言训练使用自行训练的 8,192 项中英字节 BPE。

语料由 WikiText-103 raw v1 的英文分片和 Wikimedia 中文维基分片组成。英语沿用官方切分，中文按文章 ID 哈希切分。分词器仅使用两个语言的训练分区，训练采样内保持两种语言等量。每种语言最多 6,000 万个训练词元。清单记录原始源文件及每个词元分区的哈希。词元化使用 pyarrow 20.0.0、tokenizers 0.22.2 与 numpy。语料只保存于实验机器，维基百科来源与许可见数据卡。 [WikiText 数据卡](https://huggingface.co/datasets/Salesforce/wikitext) · [Wikimedia Wikipedia 数据卡](https://huggingface.co/datasets/wikimedia/wikipedia)

    python -m scripts.data.prepare_duplex_text --sources /path/to/sources.json --output /path/to/tokens
    python -m training.train_duplex_text --corpus /path/to/tokens --output /path/to/text-run

[语料清单](text_corpus_v1.json)顶层的 `sources` 可直接交给语料准备脚本。先按各行的 `url` 下载到同目录的 `file`，脚本会验证 `sha256`。仓库同时提供训练使用的 [BPE 分词器](../../tokenizer/duplex_bpe8k.json)。

后续训练使用按时序交错的输入、内部状态更新、说听动作和已交付文本，分别评估主动开口、静默、相关输入到达时的打断和纠正，以及已有前缀的续接。使用自行编码的 RGB 帧和音频波形作为额外输入。第一轮交互验收采用受控中英语料和合成音画流。
