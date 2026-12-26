# PACS 梯度诊断与搜索效率

本次归档从 GGA实验记录.zip 中已纳入准确率归档的完整运行匹配
24 个搜索诊断文件：8 种扩展配置 × 3 个种子 × 4 个目标域 ×
101 个搜索步骤，合计 9696 条真实事件。排除不完整的调试运行。
search_manifest.csv 记录原始 ZIP 相对文件名与 SHA-256。
search_diagnostics.csv 只保留搜索过程数值和种子、域、步骤；
不是新整合代码重跑结果。旧配置没有 EMA、预算字段时保留空值。

search_summary.csv 统计每种方法 1212 条搜索事件的算术平均，
加权接受率为全部接受数量除以全部候选数量，时间为日志中的实测
秒数。反馈稳定性先在每个种子—域的 101 步序列上计算总体标准差
（ddof=0），再对 12 条轨迹等权平均；不同于准确率跨种子的
样本标准差（ddof=1）。不能将 1212 个搜索事件当作独立重复实验。

历史 Min+Global 和 V4 EMA+Budget 分别平均搜索 250 和 216.06
次候选，平均每次搜索 34.861 和 30.411 秒。该变化是历史运行
观测，不等价于端到端全训练时间下降或统计显著性证明。
V4 与 NoEMA 的 EMA 增益和接受率轨迹标准差平均值可从汇总表
复算；历史固定预算与 Min+Global 的准确率记录相同，不应作为
两组独立证据夸大实验数量。

historical_r18_erm_gradient_raw_3seeds.csv 与
historical_r18_gradient_comparison_raw.csv 是用户已保存的早期
R18 后处理分析表，来自 GGA_review_20261225_182447.tar.gz 中
analysis/R18/gradient_similarity 目录；这两份表不是逐搜索事件
原始日志，不与 9696 条扩展诊断合并计算。

## 重新生成表格与图

```bash
python scripts/summarize_search.py
python scripts/plot_pacs.py
```

绘图需安装 Matplotlib。默认输出 outputs/pacs_figures 下五张 PNG，
不会触发训练。assets/pacs_results 保留五张依据当前归档数据生成的
代表性图表（准确率、预算与耗时、梯度相似度、梯度迭代曲线、EMA 稳定性），
不是实验报告中全部历史图的原样复制。原报告的其他图表仍需根据
各自原始分析文件追溯。
