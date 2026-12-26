# 实现结构与数据流

```text
configs/pacs_r18.json → scripts/run_pacs.py → train_all.py
                                               │
                             src/domainbed/datasets 与 networks
                                               │
                              trainer → ERM / ERM_GGA / Extended
                                               │
                             evaluator → results.jsonl / diagnostics
                                               │
                         历史记录归档 → scripts/summarize_*.py
                                               │
                                       scripts/plot_pacs.py
```

- 数据与增强：`src/domainbed/datasets/`。
- 模型与优化：`src/domainbed/networks.py`、`optimizers.py`。
- 原算法：`src/domainbed/algorithms/algorithms.py`。
- 拓展：`src/domainbed/algorithms/gga_extended.py`，在源域小批次
  上计算梯度，比较最小或平均成对余弦相似度，搜索有限扰动邻域。
  LC-GGA 使用分层扰动，V4 用 EMA 反馈决定下一次候选预算。
- 训练与评价：`trainer.py`、`evaluator.py`；保留原入口和算法名称，
  通过配置选择历史版本。历史选择口径和新策略的区别见
  [扩展算法说明](gga_variants.md)。
- 实验证据：`results/pacs/` 为历史结果的必要数值与来源指纹，
  `scripts/` 负责统计、复现命令和图表生成。
- 测试：人工构造的小张量、数据划分、搜索预算、结果归档回归测试；
  CI 不下载完整数据或预训练权重。

保留原论文项目入口、旧算法类和部分辅助模块，使复现工作可追溯，
不为追求统一接口而大幅重写第三方算法。历史模块尚未逐个补齐
严格类型标注和 Google 风格文档字符串；这是对课程规范的已知差距。
