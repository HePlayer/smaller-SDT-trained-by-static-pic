# Baseline2 · 栅格墨迹生成

这一版直接根据一张参考手写字和目标印刷字生成墨迹图。训练使用同作者异字配对，对目标原图做前景加权重建，并约束墨迹覆盖、形变和作者差异。冻结的生成权重是 2,200 步版本，共 1,097,575 个参数。输出为 128×128 PNG。

[离线算法图解](algorithm.html)展示栅格计算图、成对训练方法、墨迹损失和对抗训练。

## 运行 Demo

在本目录执行。

```powershell
python -m pip install -r requirements.txt
python infer.py --reference path/to/reference.jpg --text "且何叶吟听啸声妨打林穿莫行" --structure-dir demo/printed --output runs/inference
```

[预生成样张](demo/generated/grid.png)。提供已知参考字后，可加 `--reference-character 徐 --calibration-steps 25` 试用单字风格向量拟合。根目录统一评估使用默认的 0 步。生成其他字时，将 `--structure-dir` 指向完整的 `StructDataset`。

## 静态图片训练

`train.yaml` 配置配对微调。栅格模型权重和训练用识字器未纳入公开源码仓库；训练前需自行提供配置所需资产。训练使用本地 `StructDataset` 及按作者存放的 `StyleDataset/Train`。

```powershell
python train.py --cache-only --set "data.root=./data"
python train.py --set "data.root=./data" --device cuda
```

训练产物写入 `runs/training`。预生成 Demo 的笔画相对厚实，复杂接点有时会变黑成团。

源码在 `src/handwrittenstyletransfer/` 按职责划分。`data/` 组织作者配对，`models/raster.py` 负责墨迹与布局预测，`geometry/` 提供墨迹和字形操作，`training/raster.py` 实现训练循环，`inference/raster.py` 负责单字校准和图像输出。
