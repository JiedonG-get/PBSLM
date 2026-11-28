# 关系规则的在线更新

使用完整 Wikidata5M 训练分区的精确图，读出关系由 8 个示例归纳。每条确认证据可替换一个主体和谓词的对象集合，空集合表示移除对应路径。查询通过叠加层读取当前图。对照中的更正采用模拟事实，基础图保持只读。

| 指标 | 结果 |
| --- | ---: |
| 图谱三元组 | 20,614,279 |
| 压缩图谱 | 93,777,927 字节 |
| 改写或移除的边 | 8 |
| 答案随依赖边更新的题 | 627 |
| 路径移除后弃答的题 | 264 |
| 未受影响的对照题 | 1,024 |
| 单次事务中位耗时 | 1.04 ms |
| SQLite 审计文件 | 45,056 字节 |

重开后准确重建全部更正。逐项撤销后恢复原来答案。该试验按显式实体 ID 查询，知识读出使用零 GPU 字节。事务单测另验证了播放期间提交一条边更正，可以修订正在播放的依赖查询。

[试验数据](report.json) · [事务记录](journal.json) · [运行代码](../../../evaluation/graph_edge_updates.py)

## 交互复测

使用 v0.5 的完整索引开启一个带持久日志的会话。

```sh
python -m runtime.graph_duplex_cli --knowledge full-tail-pages --memory graph-feedback.sqlite3 --relations 19 17 31 131 279
```

下面是实测的观测、查询与撤销命令。观测为指定主体提供一份已确认的答案，系统用它缩小候选谓词路径。对关系边的更正可用 `edge:Q对象编号:谓词编号` 作为 `slot`，`question` 填被更正的主体，`answer` 填新的对象集合。

```text
/feedback {"event_id":"example-0","slot":"observation:Q7279086","question":"Q7279086","answer":"[\"Q664\"]","source":"verified-wikidata-two-column-join"}
Q7279086
/wait
/revoke {"event_id":"undo-example-0","target_id":"example-0","source":"operator"}
```

复测中的文字输出为 `The answer is Q664.`。有兼容的停止检测检查点时，可加 `--acoustic` 启用 `--microphone` 或 `--voice-file`。音频输出支持 `--speak` 和 `--voice-wav`。[完整图谱](https://github.com/JiedonG-get/PBSLM/releases/tag/pbs-coded-object-pages-v0.5) · [交互入口](../../../runtime/graph_duplex_cli.py)
