# 自身语音混入近场输入时的暂停测试

同一原生 PBSLM v0.2 在 CPU 上运行 24 个配对场景。三组使用相同的画面、背景音、真人录音和 256 ms 独立输入时钟。对照组保留原始近场录音，另外两组叠加一段模型先前生成的语音。相对音量按整个近场输入片段的均方根计算。片段对应已发布的 v0.2 示例，该实验模拟声音串入麦克风。 [语音样例与权重](https://github.com/JiedonG-get/PBSLM/releases/tag/pbs-duplex-preview-v0.2)

| 近场输入 | 画面和人声抵达时有语音播放 | 正确暂停 | 在音频块播放中收到指令并暂停 | 误暂停 | 变色后说出正确颜色 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原始人声 | 77/96 | 8/8 | 7 | 0 | 3/12 |
| 叠加语音低 12 dB | 80/96 | 6/8 | 4 | 1 | 2/12 |
| 叠加语音低 3 dB | 79/96 | 4/8 | 4 | 1 | 4/12 |

三组都记录到零个已识别暂停的指令抵达后才开始播放的旧音频块。叠加语音越响，这组受控回放中漏掉的暂停指令越多。结果来自离线构造的混合音频和实时时钟回放。

可通过 `evaluation.duplex_live_timing` 的 `--microphone-playback` 和 `--microphone-playback-db` 重现。使用 `--fixed-ingress --supported-brief --clips-per-command 8 --output-interval 0.04 --pace-audio --device cpu`。

- [原始人声](cpu_v02_microphone_clean_v1.json.gz) · [低 12 dB](cpu_v02_microphone_moderate_v1.json.gz) · [低 3 dB](cpu_v02_microphone_loud_v1.json.gz)
- [逐块复核](cpu_v02_microphone_playback_audit_v1.json)
