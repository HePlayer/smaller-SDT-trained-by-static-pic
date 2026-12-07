# Baseline3 · 手写引导和草稿配准

冻结版配置引用的模型权重未纳入公开源码仓库，使用前需提供匹配资产。Baseline1 的轻量 SDT 负责生成轨迹。预建目录内按参考风格挑选训练作者的手写底稿，目录外按需选取代表性底稿。Baseline2 从同一参考和目标印刷字生成草稿，为整体布局和局部落点提供修正。最后根据参考的笔宽及作者特征处理墨迹。整套有 4,259,175 个参数及目录系数，每字最多 64 个几何点。

[离线算法图解](algorithm.html)展示候选选择、引导 SDT、草稿配准、分阶段训练与损失。

[静态底稿到生成轨迹](algorithm.html#trajectory)展示以「徐」生成「叶」时选中的训练作者底稿、规划锚点、引导后的点迹和最终成稿。

## 运行 Demo

在本目录执行。`--data-root` 应包含 `StructDataset` 以及与目录匹配的 `StyleDataset/Train/<作者>/XXXX.jpg`。推理只从目标作者读取一张参考图。

```powershell
python -m pip install -r requirements.txt
python infer.py --reference path/to/reference.jpg --reference-character 徐 --text "且何叶吟听啸声妨打林穿莫行" --data-root "./data" --output runs/inference
```

[预生成样张](demo/generated/grid.png)。私有扫描参考图及含原始扫描的对照图不随仓库发布。直接浏览样张无需数据集。推理输出逐字 PNG、NPZ、总览和元数据。PNG 保留手写底稿墨迹，NPZ 是对应的有限点轨迹。

## 分阶段训练

根目录的 `train.py` 复用 SDT 和栅格权重，独立拟合手写目录、成对墨迹形变、渲染质量选择器和作者编码器。训练和质量拟合均读取 `StyleDataset/Train`，其中另留作者做质量拟合和作者编码验证。候选输出包含配套 YAML、资产和校验清单。

```powershell
python train.py --data-root "./data" --device cuda --output runs/candidate
python infer.py --release-dir runs/candidate --reference path/to/reference.jpg --reference-character 徐 --text "吟穿" --output runs/candidate_demo
```

可用 `--stages author` 等选项单独重拟合。训练墨迹形变会一并重拟合与之配套的渲染选择器。`--writers`、`--characters` 和 `train.yaml` 可缩小试验预算。换用单独训练的基础模型时，可指定 `--trajectory-checkpoint` 或 `--raster-checkpoint`。更换轨迹权重会自动重建依赖其摘要的目录、墨迹形变和质量选择器。新入口用留出作者的原笔迹作为渲染变体的拟合样本，适合构建和评估新候选。

源码在 `src/handwrittenstyletransfer/` 下分为 `data/`、`models/`、`geometry/`、`training/`、`inference/` 和 `common/`。目录、作者编码器和成对形变各有独立训练模块；引导、配准和位移在推理模块中实现。

## 发布与评估

默认推理入口会校验 `baseline3.yaml` 和 `weights/manifest.json` 所列六份资产的 SHA-256。冻结发布使用这些权重，分阶段训练写入独立的候选目录。

[消融表和扩训依据](evaluation/README.md)。
