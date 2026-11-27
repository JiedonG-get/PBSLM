# 反馈账本长历史更新时间

每种历史长度运行三次配对对照，交替安排运行顺序。每次从同一个数据库快照出发，使用同样的四个活跃槽、更新与撤销顺序。每种长度的 120 份反馈凭据及每次运行结束时的适配器状态逐项一致。表中只测 SQLite 事务与当前反馈处理，适配器用固定逻辑代替模型训练。建库及首次创建索引耗时单独排除在计时之外。

| 既有更新 | 操作 | 原版中位数 | 索引版中位数 | 原版 P95 | 索引版 P95 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | apply | 4.425 ms | 4.043 ms | 8.139 ms | 6.837 ms |
| 0 | revoke_inactive | 4.514 ms | 4.173 ms | 6.412 ms | 5.911 ms |
| 0 | revoke_active | 4.467 ms | 4.156 ms | 6.136 ms | 7.350 ms |
| 1,000 | apply | 17.566 ms | 4.251 ms | 20.798 ms | 6.870 ms |
| 1,000 | revoke_inactive | 17.626 ms | 4.055 ms | 19.472 ms | 5.578 ms |
| 1,000 | revoke_active | 17.794 ms | 4.557 ms | 20.223 ms | 6.268 ms |
| 10,000 | apply | 139.098 ms | 4.565 ms | 144.014 ms | 6.527 ms |
| 10,000 | revoke_inactive | 139.784 ms | 4.046 ms | 144.889 ms | 5.445 ms |
| 10,000 | revoke_active | 139.726 ms | 4.411 ms | 143.206 ms | 5.733 ms |

使用 Python 3.12.3、SQLite 3.45.1。真实交互中的更新还包含路由、模型推理或 LoRA 训练，此表的加速比例只用于账本。

    python3 -m evaluation.ledger_history_benchmark --output tmp/ledger-history-benchmark.json

[原始测量和源码哈希](ledger_history_benchmark.json)
