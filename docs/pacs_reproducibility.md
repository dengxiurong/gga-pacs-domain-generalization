# PACS 历史实验与复现说明

本目录整理课题已有正式实验，而非新整合代码重新训练后的结果。
新增统一实现基于功能分支提交 e33aebd；历史日志未记录确切 Git
提交号，不能把该提交当作历史训练的代码版本。

## 配置与运行

`configs/pacs_r18.json` 从 36 组完整历史日志的 args/hparams 提取
12 种方法的共同及特有参数，每种方法均使用三个随机种子 0、1、2。
配置为新训练入口的复现配方，并非历史命令的逐字还原。
省略目标域参数表示四个留一域任务；为节约存储不默认重建历史权重。
历史分层扰动保留 historical 策略；bounded 是未纳入历史结果的新策略。

在有 PyTorch CUDA 环境且项目包已安装的仓库根目录：

```bash
python scripts/run_pacs.py v4_ema_budget --seed 0 --data-dir ./datasets
# 以上仅预览，真正启动 5001 步配置需显式追加 --execute。
python scripts/summarize_pacs.py
```

上述配方用于复查和将来复现；不宣称整合代码能逐位重现历史完整训练。

## 数据与统计口径

PACS 四域顺序及样本数来自训练日志：art_painting 2048、
cartoon 2344、photo 1670、sketch 3929；共 9991 张图像，7 类。
源域按照 trial_seed=0 和 0.2 holdout 比例分成训练和验证部分；
目标域不参与梯度优化。评估器的 test_in/test_out 表示目标域
两个互斥划分上的准确率，均不是源域训练准确率。
完整目标域准确率为二者按实际样本数加权。旧日志未记录
test_target_all 时，本归档按日志样本数和划分规则重新计算；
新日志保存的值经重新计算核对一致。CSV 字段 target_all_origin
区分 derived_split_sizes 与 logged。原始准确率使用 0–1 比例，
汇总后的 mean_pct 和 std_pct 使用百分比。

两种口径分开保存：

- final：每个种子、每个目标域固定 step 5000，复核 V5.0 报告。
- source：每个种子、目标域选择 train_out 最高的检查点；
  相同时取最早步数，仅按源域验证属性选模。

每个种子先对四个目标域等权平均，再跨三个种子计算均值与样本
标准差（ddof=1）。不能将 12 个域—种子观测当作 12 个独立种子。
历史运行在训练过程中记录目标域表现，不能据此证明所有方法选择
或调参决策均未使用目标域信息；历史结果为描述性研究证据。
不使用目标域 oracle 作为主要选模标准。

## 归档内容

- run_manifest.csv：36 个正式运行，原 ZIP 相对路径与 SHA-256。
- source_snapshot_hashes.csv：用户提供的历史源码快照文件指纹；
  快照与历史运行的对应为现有资料中的归属，不是确切训练提交证明。
- checkpoint_accuracy.csv：14544 条精简检查点记录。
- final_accuracy.csv / source_selected_accuracy.csv：各 144 条。
- accuracy_summary.csv：12 种配置在两种口径下的均值和样本标准差。

原始材料来自 GGA实验记录.zip 与 GGA_source_audit_20261226_140710.zip。
仅归档必要数值和相对文件标识，不上传完整数据集、模型权重、缓存
或私人绝对路径。梯度与效率诊断另见 [搜索分析](pacs_search_analysis.md)。
各域及最差域汇总由 scripts/summarize_domains.py 生成；
最差域均值是先按域跨三个种子平均再取最小，另列先按种子
取最小域再求均值及样本标准差。历史下载日期、确切数据版本与
原始压缩包校验值尚未核实；不虚构未知信息。
