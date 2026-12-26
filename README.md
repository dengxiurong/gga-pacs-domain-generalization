# GGA：域泛化中的梯度一致性研究与复现

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0.1-orange)
![CUDA](https://img.shields.io/badge/CUDA-11.8-green)
![License](https://img.shields.io/badge/License-MIT-green)
![Python CI](https://github.com/dengxiurong/gga-pacs-domain-generalization/actions/workflows/ci.yml/badge.svg)

基于 CVPR 2025 论文
[Gradient-Guided Annealing for Domain Generalization](https://arxiv.org/abs/2502.20162)，
在 PACS 数据集上开展 ERM 与梯度引导退火（GGA）的适配复现，
进一步探索梯度相似度目标、分层扰动及基于 EMA 的自适应搜索预算，
研究梯度一致性、跨域泛化性能与搜索计算成本之间的关系。

| 实验配置 | 随机种子 | 目标域 | 目标域运行任务 | 检查点记录 | 搜索诊断记录 |
|---:|---:|---:|---:|---:|---:|
| 12 | 3 | 4 | 144 | 14,544 | 9,696 |

## 方法与功能

- **基础算法复现：** 在 PACS 数据集上复现 ERM 与原始 GGA，
  分析不同扰动幅度对域泛化性能的影响。
- **梯度一致性分析：** 比较最小与平均梯度余弦相似度目标，
  研究不同梯度优化目标的效果。
- **分层扰动拓展：** 引入 LC-GGA，分析不同网络层的梯度冲突
  及分层扰动策略。
- **自适应搜索优化：** 构建基于 EMA 反馈与动态候选搜索预算的
  V4 策略，开展去除 EMA、固定预算及平滑系数敏感性实验。
- **实验评价与可视化：** 支持四域留一、多随机种子实验、
  梯度诊断、结果统计及搜索效率分析。

[结构与数据流](docs/architecture.md) ·
[扩展算法](docs/gga_variants.md) ·
[实验复现说明](docs/pacs_reproducibility.md) ·
[搜索诊断](docs/pacs_search_analysis.md)

## 项目架构

```mermaid
flowchart TD
    A[PACS 数据集] --> B[留一域实验划分]
    B --> C[三个源域]
    B --> D[未见目标域]
    C --> E[ResNet-18 特征提取]
    E --> F[ERM 基线]
    E --> G[GGA 梯度引导退火]
    G --> H[梯度相似度目标比较]
    G --> I[全局与分层扰动]
    G --> J[EMA 与自适应搜索预算]
    F --> K[训练与检查点记录]
    H --> K
    I --> K
    J --> K
    K --> L[源域验证选模与固定末步评价]
    D --> M[目标域性能评价]
    L --> M
    M --> N[准确率与梯度诊断统计]
    N --> O[实验结果与可视化]
```

项目按照数据处理、模型构建、算法优化、训练评估及实验分析
进行模块化组织。详细模块职责与数据流见
[架构说明](docs/architecture.md)。

## 环境与安装

历史实验及主要训练环境如下：

| 环境项目 | 配置 |
|---|---|
| 操作系统 | Linux |
| Python | 3.10.12 |
| 深度学习框架 | PyTorch 2.0.1+cu118 |
| Torchvision | 0.15.2+cu118 |
| CUDA Wheel | 11.8 |
| GPU | NVIDIA GeForce RTX 3090 |

采用 Python 3.10，以保留已经验证的历史训练环境。
完整训练建议使用兼容 CUDA 11.8 wheel 的 NVIDIA GPU 环境。
实验统计、可视化和 CPU 单元测试不需要 GPU。

### GPU 训练环境

从仓库根目录开始创建虚拟环境：

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

python -m pip install torch==2.0.1 torchvision==0.15.2 \
    --index-url https://download.pytorch.org/whl/cu118

python -m pip install -e ".[dev,analysis]" \
    -c environment/constraints-cu118.txt
```

### CPU 测试环境

如仅需要代码检查、单元测试和实验结果复算，
可以在创建虚拟环境后使用 CPU 版本的依赖：

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cpu

python -m pip install numpy==1.26.4
python -m pip install -e ".[dev,analysis]"
```

已有兼容训练环境无需重复安装依赖，可执行：

```bash
python -m pip install -e . --no-deps
```

项目依赖统一声明于 [pyproject.toml](pyproject.toml)，
历史实测环境与依赖约束见 [环境说明](docs/environment.md)。
完整全新 GPU 环境的安装与全量训练仍需实际验证。

## 数据准备

本项目使用 PACS 数据集，共包含 9,991 张图像、7 个类别和
4 个视觉域。

| 目标域 | 图像数量 |
|---|---:|
| Art Painting | 2,048 |
| Cartoon | 2,344 |
| Photo | 1,670 |
| Sketch | 3,929 |
| 合计 | 9,991 |

数据获取来源与使用说明见 [data/README.md](data/README.md)。

将数据放置为以下目录结构：

```text
datasets/
└── PACS/
    ├── art_painting/
    ├── cartoon/
    ├── photo/
    └── sketch/
```

执行数据完整性检查：

```bash
python scripts/check_pacs.py --data-dir ./datasets --sha256
```

当前数据样本分布及目录指纹见
[data/pacs_manifest.json](data/pacs_manifest.json)。

数据目录通过命令行指定。仓库不提交完整数据集、
预训练权重及训练缓存。

## 快速开始

安装依赖后，在仓库根目录可执行以下命令，
无需下载 PACS 数据或启动 GPU 训练：

```bash
# 查看训练与实验入口
python train_all.py --help
python scripts/run_pacs.py --help
python posthoc_gradient_similarity.py --help

# 复算历史实验结果
python scripts/summarize_pacs.py
python scripts/summarize_domains.py
python scripts/summarize_search.py

# 生成实验图表
python scripts/plot_pacs.py
```

绘图脚本根据已归档的 CSV 指标生成 5 张实验图，
默认输出至 `outputs/pacs_figures/`。

如需从历史 V7 模型检查点重新计算逐域梯度相似度（而不是复算已归档 CSV），
可使用以下独立入口：

```bash
python posthoc_gradient_similarity.py \
    --results-dir ./historical_results/PACS \
    --data-dir ./datasets \
    --output-dir ./outputs/gradient_similarity
```

该脚本保留历史 ERM/GGA 的六个运行目录名、每折 step 5000 检查点、
每域 48 张图像和五批次的分析设置。需要自己保存的可信模型检查点、
PACS 数据及可用的预训练权重缓存或下载环境；这些不随仓库分发。
输出目录请单独指定，避免覆盖历史归档。

## 训练与评估

### 实验设置

| 参数 | 配置 |
|---|---|
| 数据集 | PACS |
| 主干网络 | ImageNet 预训练 ResNet-18 |
| 输入图像尺寸 | 224 × 224 |
| 实验协议 | Leave-One-Domain-Out |
| 随机种子 | 0、1、2 |
| Trial Seed | 0 |
| Batch Size | 48 |
| Optimizer | Adam |
| Learning Rate | 3e-5 |
| Weight Decay | 1e-4 |
| Dropout | 0.5 |
| 正式训练 | 每折 5001 步，日志最后一步为 5000 |
| 源域验证集比例 | 0.2 |
| GGA 主对照搜索窗口 | Step 100–200 |
| GGA 主对照候选数 | 250 |

所有历史实验的具体参数见
[configs/pacs_r18.json](configs/pacs_r18.json)。

### 正式实验

预览实验命令，不执行训练：

```bash
python scripts/run_pacs.py v4_ema_budget \
    --seed 0 --data-dir ./datasets
```

启动单个随机种子的四折实验：

```bash
python scripts/run_pacs.py erm \
    --seed 0 --data-dir ./datasets --execute

python scripts/run_pacs.py v4_ema_budget \
    --seed 0 --data-dir ./datasets --execute
```

复现三个随机种子的 ERM 与 V4 实验：

```bash
for method in erm v4_ema_budget; do
    for seed in 0 1 2; do
        python scripts/run_pacs.py "$method" \
            --seed "$seed" \
            --data-dir ./datasets \
            --execute
    done
done
```

训练结果默认保存至 `train_output/`。

### GPU 冒烟测试

以下命令用于验证单折训练与扩展算法的基本运行流程，
采用随机初始化及短程调试设置，不作为正式实验结果。

```bash
python train_all.py smoke_v4 --data_dir ./datasets --dataset PACS \
    --algorithm ERM_GGA --gga_variant v4 --test_envs 3 \
    --resnet18 True --pretrained False --swad False --batch_size 4 \
    --start_step 0 --end_step 2 --na 3 --gga_budget_min 1 \
    --gga_budget_max 3 --debug
```

### 评价协议

实验遵循 PACS 四域留一设置，每次保留一个目标域，
其余三个源域用于训练与验证。目标域不参与梯度优化。

历史实验结果采用两种评价口径：

- **源域验证选模：** 选择源域验证准确率（`train_out`）
  最高的检查点，相同时选择最早步。
- **固定末步评价：** 统一使用 Step 5000 的检查点，
  用于比较相同训练步数下的最终性能。

完整目标域准确率按目标域两个互斥划分的实际样本数加权计算；
每个随机种子先对四个目标域等权平均，再跨三个随机种子计算
均值与样本标准差。

## 主要结果

### 原论文与自主复现

原论文采用 ImageNet 预训练的 ResNet-50，在 PACS 上报告
ERM 85.5%、GGA 86.4% 和 GGA-L 86.5% 的准确率。

本项目采用 ResNet-18 开展课程规模复现及扩展研究，
由于主干网络、实验规模和评价协议存在差异，
研究重点为统一实验设置下不同方法的相对表现。
本文未独立复现原论文 GGA-L，LC-GGA 与 V4 属于自主扩展实验。

### 域泛化性能

| 方法 | 源域选模准确率（%） | 固定末步准确率（%） | 最差域均值（%） |
|---|---:|---:|---:|
| ERM | 80.92 ± 0.89 | 81.46 ± 0.33 | 73.43 |
| GGA（ρ=10⁻⁵） | 80.16 ± 0.77 | 81.27 ± 0.73 | 71.12 |
| LC-GGA-Min | 80.54 ± 0.51 | 81.34 ± 0.95 | 71.16 |
| Min+Global | 81.61 ± 0.59 | **81.55 ± 0.69** | 74.66 |
| V4 EMA+Budget | 80.98 ± 0.60 | 81.47 ± 0.40 | 73.54 |
| V4 NoEMA+Budget | **81.79 ± 0.68** | 80.64 ± 1.06 | **75.68** |

注：准确率表示三个随机种子的四域宏平均值与样本标准差。
最差域均值为源域选模口径下，各目标域跨种子平均准确率的最小值。
加粗表示当前表格中各评价指标的最高均值。

![历史准确率比较](assets/pacs_results/accuracy.png)

在当前复现设置下，原始 GGA 未能重复原论文报告的准确率优势。
相比 ERM，Min+Global 在源域选模口径下的平均准确率提高约
0.69 个百分点，最差域准确率提高约 1.23 个百分点，
表现出一定的跨域泛化与稳定性优势。V4 NoEMA+Budget
则在源域选模口径下取得了本表最高的平均准确率。

### 梯度一致性与搜索效率

V4 EMA+Budget 在固定候选搜索预算的基础上引入
EMA 反馈平滑与自适应预算控制，以改善搜索效率和反馈稳定性。

| 搜索指标 | Min+Global | V4 EMA+Budget | 降幅 |
|---|---:|---:|---:|
| 平均候选搜索数量 | 250 | 216.06 | 13.57% |
| 平均单次搜索耗时（s） | 34.86 | 30.41 | 12.77% |

![搜索成本对比](assets/pacs_results/search_cost.png)

与 NoEMA+Budget 相比，V4 EMA+Budget 的 Gain 标准差
降低约 74.94%，Accept 标准差降低约 74.60%。

上述实验表明，EMA 反馈能够平滑搜索过程，
但梯度一致性与搜索效率的改善并不必然转化为
最终分类准确率的提升。现有结果反映了优化过程、
搜索成本及跨域泛化性能之间的权衡，
尚不构成统计显著性或整体训练耗时改善的证明。

### 实验结果与可视化

| 结果文件 | 内容 |
|---|---|
| [准确率汇总](results/pacs/accuracy_summary.csv) | 两种评价口径下的平均准确率与标准差 |
| [各域准确率](results/pacs/domain_accuracy_summary.csv) | 四个目标域及最差域统计 |
| [搜索诊断](results/pacs/search_diagnostics.csv) | 梯度相似度、搜索增益、接受率和预算 |
| [搜索统计](results/pacs/search_summary.csv) | 搜索效率与反馈稳定性汇总 |
| [实验运行清单](results/pacs/run_manifest.csv) | 正式实验记录及来源校验信息 |

[梯度变化曲线](assets/pacs_results/gradient_curve.png) ·
[梯度相似度对比](assets/pacs_results/gradient_similarity.png) ·
[EMA 稳定性](assets/pacs_results/ema_stability.png)

以上结果均来自已有正式历史实验，可通过仓库提供的统计与绘图脚本
进行复算。详细评价协议见
[实验复现说明](docs/pacs_reproducibility.md)。

## 项目结构

```text
.github/              GitHub Actions CI 与 PR 模板
src/domainbed/        算法、数据、网络、训练及评价模块
configs/              历史实验配置
scripts/              实验入口、数据校验、统计与绘图
tests/                自动化测试
results/pacs/         历史实验指标、来源清单及汇总结果
assets/pacs_results/  代表性实验图表
data/                 数据来源与完整性说明
environment/          历史环境依赖约束
docs/                 架构、实验复现及工程验收文档
train_all.py          训练与评估入口
pyproject.toml        项目依赖与工具配置
```

## 测试与质量检查

项目使用 Ruff 进行静态代码检查与格式规范，
使用 pytest 验证关键数据处理、算法逻辑和实验归档一致性。

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

已完成的验证包括：

- Ruff 静态检查及格式检查。
- 18 项自动化测试全部通过，包括后处理接口和 V4 训练冒烟测试。
- GGA 扩展算法短程 GPU 运行测试。
- 14,544 条历史检查点记录一致性核验。
- 9,696 条历史搜索诊断记录一致性核验。
- 5 张代表性实验图重新生成。

新增自动化测试覆盖后处理 CLI 的导入和缺失文件检查，以及
使用临时生成图片的两步 V4 CPU 训练、评价和日志输出。
最终通过情况以本次提交的 CI 为准；不代表正式 PACS 实验重跑。

GitHub Actions 自动执行 CPU 环境下的质量检查、
单元测试、训练入口检查及历史实验绘图，
不承担完整 GPU 训练。

详细验证范围与待完善事项见
[工程验收说明](docs/delivery_checklist.md)。

## 代码来源与项目贡献

### 代码来源

本项目基于 Ballas 与 Diou 在 CVPR 2025 发表的论文
[Gradient-Guided Annealing for Domain Generalization](https://arxiv.org/abs/2502.20162)，
在原作者实现的基础上开展算法复现与拓展研究。

相关代码来源：

- [GGA](https://github.com/aristotelisballas/GGA)：梯度引导退火算法。
- [SWAD](https://github.com/khanrc/swad)：训练框架及相关实现。
- [DomainBed](https://github.com/facebookresearch/DomainBed)：域泛化实验框架。

项目保留原始 MIT 许可证，详见 [LICENSE](LICENSE)。
数据集、预训练权重及第三方依赖遵循各自的许可条款。

### 主要研究工作

- 在 ResNet-18 与 PACS 四域留一设置下复现 ERM 和 GGA，
  完成扰动幅度敏感性实验。
- 比较最小与平均梯度相似度目标，并研究 LC-GGA 分层扰动策略。
- 构建基于 EMA 反馈的 V4 自适应候选搜索预算策略，
  开展组件消融及平滑系数敏感性分析。
- 整理 12 种实验配置、36 组种子运行及相应的 144 次目标域训练任务，
  建立多随机种子实验评价与梯度诊断分析流程。
- 完成实验配置统一、模块化代码整理、结果统计、
  可视化、自动化测试及 GitHub CI 工程配置。

具体个人或团队贡献以实际承担的课程任务、
Issue、Pull Request 及提交记录为准。

### 已知限制

- 本项目采用 ResNet-18，与原论文的 ResNet-50 实验配置存在差异，
  不将当前结果视为原论文性能的严格同配置复现。
- 历史训练过程记录了目标域评价指标。虽然源域选模统计仅依据
  源域验证准确率，但不能证明历史全部超参数决策严格遵循
  目标域盲测协议。
- 当前仓库为历史实验代码的统一整合版本，已通过短程 GPU 测试
  与自动化质量检查，尚未重新完成全部正式训练，
  不保证历史结果逐位重现。
- 历史精确训练提交哈希未保存；PACS 历史下载版本、下载日期、
  许可文本及原始压缩包校验信息仍有待补证。
- 新增 bounded 分层尺度约束不属于历史正式实验配置，
  部分继承源码的类型标注、文档字符串及旧辅助脚本仍有完善空间。

更多信息见 [实验复现说明](docs/pacs_reproducibility.md)、
[数据说明](data/README.md) 与
[课程工程验收说明](docs/delivery_checklist.md)。
