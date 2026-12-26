# PACS 数据说明

PACS（Photo, Art painting, Cartoon, Sketch）来自 Li 等，
*Deeper, Broader and Artier Domain Generalization*, ICCV 2017。
原始项目页：<http://www.eecs.qmul.ac.uk/~dl307/project_iccv2017>。
本项目沿用 [GGA](https://github.com/aristotelisballas/GGA)/
[DomainBed](https://github.com/facebookresearch/DomainBed) 的目录约定。

请从合法来源取得数据，并遵循来源的数据使用与再分发条款。
原项目代码的 MIT 许可证不自动覆盖 PACS 图像。现有资料未保存
可独立核实的数据集许可证文本、下载日期、压缩包哈希或明确版本编号；
这些信息不得凭空填写。仓库仅提供代码、精简指标和数据说明，
不再分发原始图像。历史数据与新下载数据是否逐字节相同尚无法证明。

解压目录（默认示例为仓库根目录下 `datasets/`）：

```text
datasets/
└── PACS/
    ├── art_painting/<class>/<image>
    ├── cartoon/<class>/<image>
    ├── photo/<class>/<image>
    └── sketch/<class>/<image>
```

历史日志记录各域图像数依次为 2048、2344、1670、3929，
总计 9991 张，7 类（dog、elephant、giraffe、guitar、horse、
house、person）。使用实际数据运行：

```bash
python scripts/check_pacs.py --data-dir ./datasets --sha256
```

工具按域和类别校验 ImageFolder 支持的图像扩展名，输出相对路径
与文件字节的组合 SHA-256；该值是当前目录指纹，不是官方发布包哈希，
也不证明历史训练使用相同字节。若保存其他来源的原始压缩包，应另记
下载日期、来源、使用条款与压缩包 SHA-256。

每次留出一个目标域，其余三个域参与训练；按 `trial_seed=0`
将源域拆成 80% 训练和 20% 验证（取整以代码为准）。目标域不进入
梯度优化。旧评估器也对目标域分成两个互斥部分用于记录准确率。
预处理位于 `src/domainbed/datasets/`，采用该版本的 ImageNet
归一化、训练增强和 224×224 评估尺寸。历史训练日志在检查点记录
目标域表现；虽然 source 统计仅按源域验证选模，不能证明历史调参
全过程未查看目标域。详见 [实验复现说明](../docs/pacs_reproducibility.md)。
