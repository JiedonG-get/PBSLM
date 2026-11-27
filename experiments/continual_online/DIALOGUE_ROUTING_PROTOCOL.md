# 普通文本路由与更正诊断

使用相同冻结 Qwen3-1.7B，比较旧单次路由、请求与变更分类拆分、抽取后验证，以及加入独立公告判断的组合。先用开发数据确定提示，再冻结八个此前未出现的场景和 64 条独立输入。英汉各半，覆盖正式换值、无新值的撤回、传闻、原值复述、同实体不同属性、另一实体同属性、直接请求和引用问句。

候选路由接收当前问句、上一回答和当前输入。抽取的新值须是输入中的完整片段，英文匹配检查边界，撤回由模型判定。比较所有输入的路由准确率，单列错误更正、漏更正、直接请求命中，以及更正路线是否得到正确的值或撤回事由。金标由离线评分读取。这里检验文本是否声称确认，真实来源认证由应用负责。此诊断在独立的当前轮样本上运行。

    python -m evaluation.dialogue_routing_development --model-dir /path/to/Qwen3-1.7B \
      --output tmp/dialogue-routing-dev.json
    python -m evaluation.dialogue_routing_development --model-dir /path/to/Qwen3-1.7B \
      --fixtures evaluation/fixtures/dialogue_routing_holdout_v1.json \
      --output tmp/dialogue-routing-holdout.json
