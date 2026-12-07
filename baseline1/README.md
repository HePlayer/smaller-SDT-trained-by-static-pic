# Baseline1 · 静态伪轨迹 SDT

用静态手写图提取、分割并等弧长采样笔段，以伪轨迹训练缩小后的 SDT。推理只需同一作者的一张手写参考和目标印刷字。模型输出 `[dx, dy, down, up, EOS]`，最多 64 个几何点。冻结权重文件未纳入此公开源码仓库；原 64 点模型第 100 轮共有 2,624,923 个参数，推理使用 2,525,979 个。运行推理前需自行提供匹配 checkpoint。

[离线算法图解](algorithm.html)包含编码流程、计算图、教师强制与各项损失。

[静态图转笔迹说明](algorithm.html#trajectory)用文字和伪代码解释墨迹掩码、骨架图、路径遍历及点采样；为保护数据集作者，真实扫描与其派生演示素材未公开。

## 运行 Demo

在本目录执行。三个 baseline 可共用同一个 Python 3.10+ 环境。

```powershell
python -m pip install -r requirements.txt
python infer.py --reference path/to/reference.jpg --text "且何叶吟听啸声妨打林穿莫行" --structure-dir demo/printed --output runs/free
python infer.py --reference path/to/reference.jpg --reference-character 徐 --text "且何叶吟听啸声妨打林穿莫行" --structure-dir demo/printed --mode guided --output runs/guided
```

[自由生成样张](demo/free/grid.png) · [印刷引导样张](demo/guided/grid.png)。两种模式均输出逐字 PNG、NPZ 和 `metadata.json`。自由模式允许模型自行结束，生成记录会标明是否预测了 EOS。生成其他字时，将 `--structure-dir` 指向完整的 `StructDataset`。

## 静态图片训练

数据根目录下需要 `StructDataset/char_XXXX.jpg`、`StyleDataset/Train/<作者>/XXXX.jpg` 和 `StyleDataset/Test/<作者>/XXXX.jpg`。配置沿用原始作者划分及固定六字示例。

```powershell
python train.py --inspect
python train.py --set "data.root=./data" --smoke-test
python train.py --set "data.root=./data"
```

`train.yaml` 配置训练，输出进入 `runs/training`。源码位于 `src/handwrittenstyletransfer/`。`data/` 构建样本，`geometry/skeleton.py` 编码伪轨迹，`models/sdt.py` 定义模型，`training/` 保存训练循环与损失，`inference/decoder.py` 管理解码。
