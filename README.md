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

原论文采用 ImageNet 预训练的 ResNet-50，在 PACS 数据集上取得了 ERM 85.5%、GGA 86.4% 和 GGA-L 86.5% 的准确率。本项目在 ResNet-18 下开展课程规模复现，并进一步研究梯度相似度目标、扰动方式及自适应搜索预算对域泛化性能的影响。

### 域泛化性能

实验采用 PACS 四域留一协议，设置三个随机种子，并基于源域验证准确率选择检查点（准确率相同时选取最早步）。完整目标域准确率按实际样本数加权计算，最终指标为四域宏平均值及跨随机种子的样本标准差。

| 方法 | 平均准确率（%） | 最差域均值（%） |
|---|---:|---:|
| ERM | 80.92 ± 0.89 | 73.43 |
| GGA（ρ=10⁻⁵） | 80.16 ± 0.77 | 71.12 |
| LC-GGA-Min | 80.54 ± 0.51 | 71.16 |
| Min+Global | 81.61 ± 0.59 | 74.66 |
| V4 EMA+Budget | 80.98 ± 0.60 | 73.54 |
| V4 NoEMA+Budget | 81.79 ± 0.68 | 75.68 |

最差域均值为四个目标域各自跨种子平均准确率中的最小值。实验同时保留固定末步（Step 5000）的统计结果，用于分析模型选择规则对泛化性能的影响。

![历史准确率比较](assets/pacs_results/accuracy.png)

在当前复现设置下，原始 GGA 未能重复原论文报告的性能提升。Min+Global 相比 ERM 的平均准确率提高约 0.69 个百分点，最差域准确率提高约 1.23 个百分点，表现出一定的泛化性能与稳定性优势。此外，V4 NoEMA+Budget 在源域选模口径下取得了较高的平均准确率。

### 梯度一致性与搜索效率

在固定预算 GGA 的基础上，V4 引入 EMA 反馈平滑与自适应候选搜索预算，以减少搜索开销并改善反馈稳定性。

| 搜索指标 | Min+Global | V4 EMA+Budget | 降幅 |
|---|---:|---:|---:|
| 平均候选搜索数量 | 250 | 216.06 | 13.57% |
| 平均单次搜索耗时（s） | 34.86 | 30.41 | 12.77% |

![搜索成本对比](assets/pacs_results/search_cost.png)

与 NoEMA+Budget 相比，V4 EMA+Budget 的 Gain 标准差下降约 74.94%，Accept 标准差下降约 74.60%。实验结果表明，EMA 反馈能够平滑搜索过程，但搜索效率与梯度一致性的改善并不必然带来最终分类准确率的提升。

上述结果体现了梯度一致性、搜索成本与跨域泛化性能之间的权衡，相关结论基于现有三随机种子实验，尚不构成统计显著性证明或完整训练耗时的改善结论。

### 实验结果与可视化

- [准确率汇总](results/pacs/accuracy_summary.csv)
- [各目标域准确率](results/pacs/domain_accuracy_summary.csv)
- [搜索诊断统计](results/pacs/search_summary.csv)
- [梯度变化曲线](assets/pacs_results/gradient_curve.png)
- [梯度相似度对比](assets/pacs_results/gradient_similarity.png)
- [EMA 反馈稳定性](assets/pacs_results/ema_stability.png)

所有结果均来源于已完成的正式历史实验，可通过仓库提供的统计与绘图脚本进行复算。详细评价协议见[实验复现说明](docs/pacs_reproducibility.md)。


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

### 代码与研究来源

本项目基于 Ballas 与 Diou 在 CVPR 2025 发表的论文 [Gradient-Guided Annealing for Domain Generalization](https://arxiv.org/abs/2502.20162)，在原作者实现的基础上开展 PACS 域泛化实验与扩展研究。

相关代码来源：

- [GGA](https://github.com/aristotelisballas/GGA)：梯度引导退火算法与基础训练实现。
- [SWAD](https://github.com/khanrc/swad)：训练框架及相关实现。
- [DomainBed](https://github.com/facebookresearch/DomainBed)：域泛化实验框架与数据处理基础。

项目保留原始 MIT 许可证，详见 [LICENSE](LICENSE)。数据集、预训练权重及第三方依赖遵循各自的使用与许可条款。

### 项目贡献

本课程项目围绕原论文复现、算法拓展、实验分析及工程化交付开展以下工作：

- 在 ResNet-18 和 PACS 四域留一设置下复现 ERM 与原始 GGA，分析扰动幅度对泛化性能的影响。
- 比较最小与平均梯度相似度目标，并研究分层扰动策略 LC-GGA。
- 设计并验证基于 EMA 反馈的自适应搜索预算策略 V4，开展组件消融与平滑系数敏感性实验。
- 完成 12 种实验配置、36 组多种子运行及 144 次目标域训练任务，整理 14,544 条检查点记录与 9,696 条搜索诊断记录。
- 建立统一的实验配置、结果统计与可视化流程，完成模块化代码整理、自动化测试及 GitHub CI 配置。

其中 LC-GGA 与 V4 属于本项目的自主扩展实验，不等同于原论文提出的 GGA-L。

### 已知限制

- 本项目采用 ResNet-18，与原论文的 ResNet-50 实验设置存在差异，因此不将当前结果视为原论文性能的严格同配置复现。
- 历史实验在训练过程中记录目标域评估指标。虽然源域选模统计仅依据源域验证准确率，但尚不能证明历史全部超参数决策均严格遵循目标域盲测协议。
- 当前仓库为历史实验代码的统一整合版本，已通过短程 GPU 测试及自动化质量检查，尚未使用整合版本重新执行全部正式训练。历史精确训练提交哈希及部分数据来源信息仍有待补充。
- 新增的 bounded 分层尺度约束未纳入历史正式实验结果；部分继承源码的类型标注与文档仍有完善空间。

更多复现细节见[实验复现说明](docs/pacs_reproducibility.md)、[数据说明](data/README.md)及[课程工程验收说明](docs/delivery_checklist.md)。


