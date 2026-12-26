# 实验与持续集成环境

- 历史实验和当前 gga-v7 的已知环境：Linux、Python 3.10.12、
  NVIDIA GeForce RTX 3090，PyTorch 2.0.1+cu118、torchvision
  0.15.2+cu118、CUDA 构建版本 11.8、cuDNN 8700。
- 2026-12-26 容器实际检查得到的主要依赖见
  [GPU 环境约束](../environment/constraints-cu118.txt)。
  同一环境还观察到 SciPy 1.15.3、imageio 2.9.0、tqdm 4.51.0；
  当前安装未检测到 scikit-learn 或 PyYAML，不将它们冒充为
  历史训练环境的真实依赖。后两者不属于本项目 PACS 入口的直接依赖。
- 旧 requirements 保存在
  [原依赖清单](GGA_original_requirements.txt)，不用于 Python 3.10 安装。
- 本项目采用 Python 3.10，保留已经实际验证的框架组合，不盲目
  升级到课程模板示例中的 Python 3.11。CUDA wheel 需兼容本机
  NVIDIA 驱动；历史驱动的确切版本尚未核实。使用
  `nvidia-smi` 和 `python -m torch.utils.collect_env` 记录新环境。
- GitHub Actions 使用 Python 3.10、PyTorch 2.5.1 CPU、
  torchvision 0.20.1、NumPy 1.26.4，执行测试、代码检查、CLI
  帮助和现有数据绘图，不进行 GPU 训练。更新后的工作流需等待
  GitHub 实际运行确认，不能用旧工作流的绿灯代替。
- 依赖声明在 pyproject.toml；GPU 约束记录一组实测主要依赖，
  不声称是完整传递依赖锁。当前环境可运行；全新安装及整合后
  全量 GPU 重跑尚未验证。不同驱动、设备或算子仍可能产生差异。
