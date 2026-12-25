# GGA：域泛化中的梯度一致性研究与复现

## 一、项目简介

本项目基于 CVPR 2025 论文《Gradient-Guided Annealing for Domain Generalization》及其公开代码，开展梯度引导退火算法（GGA）的复现与实验研究。

以 PACS 四域图像分类数据集为实验基准，采用留一域评估协议，研究源域梯度一致性与跨域泛化性能之间的关系。在复现原始算法的基础上，进一步开展梯度相似度分析、算法改进、消融实验及计算效率评估。

## 二、研究目标

1. 理解并复现 GGA 原论文的核心算法。
2. 建立 ERM 基线并开展对比实验。
3. 分析不同源域之间的梯度冲突及最小成对余弦相似度。
4. 评估模型在 PACS 未见目标域上的泛化表现。
5. 开展多随机种子、扰动幅度敏感性及退火窗口消融实验。
6. 统计训练时间和显存占用，分析算法有效性与局限性。

## 三、数据集与实验设置

- 数据集：PACS
- 任务：域泛化图像分类
- 评估协议：Leave-One-Domain-Out
- 基础模型：ResNet-18
- 基线方法：ERM
- 研究方法：Gradient-Guided Annealing（GGA）

PACS 包含四个视觉域：Art Painting、Cartoon、Photo 和 Sketch。

## 四、项目目录结构

- src/domainbed/：核心算法及训练组件
- assets/：算法原理与实验相关图片
- docs/：原始项目说明及相关文档
- train_all.py：模型训练入口
- posthoc_gradient_similarity.py：梯度相似度分析脚本
- config.yaml：实验配置
- requirements.txt：Python 依赖
- LICENSE：代码许可证

## 五、实验环境

- 操作系统：Linux
- Python：3.10.12
- GPU：NVIDIA GeForce RTX 3090
- 深度学习框架：PyTorch
- 数据集：PACS

## 六、当前开发进度

### 第一阶段：原始 GGA 算法复现

- 整理原始 GGA 代码。
- 保留核心算法与训练入口。
- 整理基础实验配置和依赖文件。
- 保留梯度相似度分析脚本。

### 后续研究计划

- 补充实验与代码完善。
- EMA 与动态搜索预算改进。
- 消融实验与敏感性分析。
- 实验结果统计与可视化。
- 自动化测试与复现文档完善。

## 七、代码来源与说明

本项目以原论文及作者公开代码为主要复现依据，在此基础上开展课程规模实验与拓展分析。

原始代码许可证及来源说明保留在项目中。课程实验与论文原始设置之间的差异将在实验报告中明确说明。

本仓库采用分阶段 Git 提交方式维护代码，记录项目的复现、改进与实验分析过程。

## 数据加载模块验证

数据加载与预处理源码位于 `src/domainbed/datasets/`。
PACS 数据集需要单独获取，仓库不包含完整数据集。

基础验证命令如下。

    python train_all.py --help
    python -m pytest -q tests/test_dataset_loader.py

当前测试覆盖模块导入，完整训练需要配置 PACS 数据路径及实验环境。

## src 包结构与安装

项目采用 src 布局，核心 Python 模块位于 src/domainbed/。

- src/domainbed/algorithms/：算法实现
- src/domainbed/datasets/：数据加载与预处理
- src/domainbed/lib/：公共工具
- src/domainbed/trainer.py：训练组件
- tests/：自动化测试
- pyproject.toml：Python 包配置

在项目根目录安装依赖并安装项目包后，可执行以下检查。

    python -m pip install -e . --no-deps
    python train_all.py --help
    python -m pytest -q tests/

其中 --no-deps 用于避免重新安装已有实验依赖。
完整训练所需依赖和数据需提前配置。

本次目录迁移保留原有算法实现和训练入口。
