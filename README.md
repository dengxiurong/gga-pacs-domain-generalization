# GGA：域泛化中的梯度一致性研究与复现

基于 CVPR 2025 论文
[Gradient-Guided Annealing for Domain Generalization](https://arxiv.org/abs/2502.20162)，
在 PACS 数据集上复现 ERM 与梯度引导退火（GGA），进一步研究梯度一致性、
分层扰动和基于 EMA 的自适应搜索预算。

## 方法与功能

- 原论文 ERM、GGA 复现及扰动幅度敏感性实验。
- 比较最小／平均梯度相似度目标和全局／分层扰动（LC-GGA）。
- V4：EMA 反馈、自适应预算、去除 EMA／固定预算消融及 beta 敏感性。
- 四域留一验证、三个随机种子、实验统计、梯度曲线与搜索效率分析。

[结构与数据流](docs/architecture.md) · [扩展算法](docs/gga_variants.md) ·
[实验复现说明](docs/pacs_reproducibility.md) ·
[搜索诊断](docs/pacs_search_analysis.md)

## 环境与安装

已验证的主要训练环境：Linux、Python 3.10.12、RTX 3090、
PyTorch 2.0.1+cu118、torchvision 0.15.2+cu118。
选择 Python 3.10 是为了保留已验证的历史训练环境。
完整训练建议使用兼容 CUDA 11.8 wheel 的 NVIDIA GPU 环境；
仅复算统计表、生成图和执行单元测试不需要 GPU。

从仓库根目录开始，使用 Python 3.10 创建环境：

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# GPU 训练环境：先安装匹配的 CUDA wheel
python -m pip install torch==2.0.1 torchvision==0.15.2 \
    --index-url https://download.pytorch.org/whl/cu118
python -m pip install -e ".[dev,analysis]" -c environment/constraints-cu118.txt
```

如只需要 CPU 测试，改用以下命令替代 CUDA wheel 和约束安装：

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.26.4
python -m pip install -e ".[dev,analysis]"
```

已有 gga-v7 环境无需重装：激活后可执行
`python -m pip install -e . --no-deps`。
依赖声明见 pyproject.toml，历史实测版本见
[环境说明](docs/environment.md)。全新环境安装仍需实际验证。

## 数据准备

PACS 共 9991 张图像，7 类，四个视觉域：
Art Painting（2048）、Cartoon（2344）、Photo（1670）、Sketch（3929）。
获取来源及放置方式见 [data/README.md](data/README.md)。
完整数据集、预训练权重、训练缓存和个人路径不纳入普通 Git 历史。

```bash
python scripts/check_pacs.py --data-dir ./datasets --sha256
```

数据路径通过命令行传入；`datasets/PACS/` 下应存在四个域目录。

## 快速开始（无需数据或 GPU）

安装依赖后，在仓库根目录执行：

```bash
python train_all.py --help
python scripts/run_pacs.py --help
python scripts/summarize_pacs.py
python scripts/summarize_domains.py
python scripts/summarize_search.py
python scripts/plot_pacs.py
```

最后一个命令依据已有历史 CSV 生成 5 张图，输出到
`outputs/pacs_figures/`，不会训练或下载数据。

## 训练与评估

ResNet-18、224×224、ImageNet 预训练；留一域训练与评估。
每次保留一个目标域，其他三个源域用于训练及验证。
统一历史配置见 [configs/pacs_r18.json](configs/pacs_r18.json)。

```bash
# 预览命令，不执行训练
python scripts/run_pacs.py v4_ema_budget --seed 0 --data-dir ./datasets
# 正式四折训练：显式追加 --execute
python scripts/run_pacs.py erm --seed 0 --data-dir ./datasets --execute
python scripts/run_pacs.py v4_ema_budget --seed 0 --data-dir ./datasets --execute
```

正式配置为每折 5001 步（日志最后一步为 5000），随机种子
0、1、2，trial_seed=0、源域留出比例 0.2。对每个方法重复三个种子。
训练入口内置检查点评估；结果默认写入 train_output/。
以下为单折 GPU 冒烟命令，使用随机初始化、短程调试，
不将其结果用于报告，也不等价于正式训练。

```bash
python train_all.py smoke_v4 --data_dir ./datasets --dataset PACS \
    --algorithm ERM_GGA --gga_variant v4 --test_envs 3 \
    --resnet18 True --pretrained False --swad False --batch_size 4 \
    --start_step 0 --end_step 2 --na 3 --gga_budget_min 1 \
    --gga_budget_max 3 --debug
```

## 主要结果

下表来自已完成的历史正式运行，非新整合代码重跑结果。
使用源域验证准确率 train_out 最高的检查点（平局取最早步）；
对每个种子四域等权平均，再计算 3 个种子的样本标准差。
完整目标域准确率按目标域两部分的实际样本数加权。

| 方法 | 完整目标域平均准确率（%） | 最差域均值（%） |
|---|---:|---:|
| ERM | 80.92 ± 0.89 | 73.43 |
| 原始 GGA（rho=1e-5） | 80.16 ± 0.77 | 71.12 |
| LC-GGA-Min | 80.54 ± 0.51 | 71.16 |
| Min+Global | 81.61 ± 0.59 | 74.66 |
| V4 EMA+Budget | 80.98 ± 0.60 | 73.54 |
| V4 NoEMA+Budget | 81.79 ± 0.68 | 75.68 |

最差域均值是四域各自跨种子均值的最小值。
报告的固定末步口径独立保留，不与源域选模结果混为一谈：
[准确率汇总](results/pacs/accuracy_summary.csv)、
[各域准确率](results/pacs/domain_accuracy_summary.csv)。

![历史准确率比较](assets/pacs_results/accuracy.png)

V4 EMA+Budget 相对 Min+Global 的平均搜索候选量从 250 降至
216.06（13.57%），平均单次搜索耗时从 34.86 s 降至 30.41 s
（12.77%）。它并非在所有选择口径下准确率最高；结果提示搜索
效率与稳定性的权衡，并不构成整体训练时间或显著性证明。

![搜索成本对比](assets/pacs_results/search_cost.png)

[梯度变化曲线](assets/pacs_results/gradient_curve.png) ·
[梯度相似度对比](assets/pacs_results/gradient_similarity.png) ·
[EMA 稳定性](assets/pacs_results/ema_stability.png)

## 项目结构

```text
.github/              CI 与 PR 模板
src/domainbed/        算法、数据、网络、训练、评价
configs/              历史实验复现配方
scripts/              命令预览、数据校验、统计、绘图
tests/                自动化测试
results/pacs/         精简历史指标、来源清单和汇总
assets/pacs_results/  代表性实验图
data/                 数据说明
environment/          实测环境约束
docs/                 架构、来源、实验与验收说明
train_all.py          原论文训练入口
```

## 测试与质量检查

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

CI 为 CPU 小规模质量检查，不承担完整训练；
[验收说明](docs/delivery_checklist.md)列出已验证范围和待确认事项。

## 代码来源、贡献与限制

课程项目在原作者实现基础上开展 PACS 实验、拓展算法与数据分析；
整合阶段使用 AI 辅助代码整理、测试和文档编写，保留原始证据，
由提交者负责解释、核对与课程政策遵守。实际个人／团队分工
以课程登记及可核实的 Issue、PR 和提交记录为准，不虚构成员。
原始来源：[GGA](https://github.com/aristotelisballas/GGA)、
[SWAD](https://github.com/khanrc/swad)、
[DomainBed](https://github.com/facebookresearch/DomainBed)。
论文作者 Ballas 与 Diou，CVPR 2025；原始 MIT 许可证保留见
[LICENSE](LICENSE)。数据及预训练权重另遵循自身条款。

已有 12 种配置、36 组完成的种子运行（每组四域）、
14544 条检查点记录和 9696 条搜索诊断记录。
历史日志未记录确切训练提交哈希；代码快照指纹只用于来源追溯。
历史训练期间记录目标域准确率，无法独立证明历史全部超参数决策
未查看目标域；不宣称其为严格冻结后的无偏目标域测试。
新整合实现已通过本地短程 GPU 与自动化测试，
不宣称重新完成所有正式训练或逐位重现。
分层 bounded 策略不属于历史实验；无新准确率主张。
PACS 历史下载来源的精确版本、许可文本、日期及压缩包哈希尚待补证。
原始继承代码还存在类型标注与文档字符串等工程债务。
