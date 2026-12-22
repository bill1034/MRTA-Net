<div align="center">

# MRTA-Net

### Learning Reliable Representations for Ultrasound Segmentation with Markov Memory and Asymmetric Transport

[English](README.md) | [简体中文](README_zh-CN.md)

</div>

![MRTA-Net](mrta-net-framework.svg)

MRTA-Net 是一种半监督超声图像分割方法。训练时，两个分支通过区域可靠性记忆、双向区域置换和特征运输协同学习。推理时只使用主分支。

## 模型代码

- [双分支网络](mrta/models/network.py)与[证据建模](mrta/models/evidential.py)
- [EMRM 区域可靠性记忆](mrta/training/markov_patch_bank.py)
- [PBRD 区域选择与同步置换](mrta/training/bayesian_displacement.py)
- [ATC 特征运输](mrta/training/entropic_ot.py)与[损失函数](mrta/training/losses.py)

本仓库只发布模型和组件函数。调用方负责训练调度与记忆更新。数据、标注、划分、训练脚本、实验结果和训练权重均未发布。

## 快速检查

请在独立的 Python 3.11 环境中从仓库根目录执行下列命令。请遵循 [EMCAD](https://github.com/SLDGroup/EMCAD) 和 [ABD](https://github.com/chy-upc/ABD) 的原始使用条款。加载器会检查上游文件的 SHA-256，请保留原始换行符。

```bash
python -m pip install torch==2.7.0 torchvision==0.22.0 timm==0.9.16 numpy==1.26.4
git -c core.autocrlf=false clone https://github.com/SLDGroup/EMCAD.git ../deps/source_context/EMCAD
git -C ../deps/source_context/EMCAD -c core.autocrlf=false checkout 26c9c31f731f749b62c5fe83f44376dac75f3aa8
git -c core.autocrlf=false clone https://github.com/chy-upc/ABD.git ../deps/ABD
git -C ../deps/ABD -c core.autocrlf=false checkout 4efd525e052c6e3601c29c1abaa4648de81cf206
```

将 [PVTv2-B2 初始化权重](https://github.com/whai362/PVT/releases/tag/v2) 放在 `../deps/pvt_v2_b2.pth`。示例仅用全零输入核对输出维度，分割头尚未训练。

```python
from pathlib import Path
import shutil
import torch
from mrta import MRTANet

root = Path('../deps')
target = root / 'source_context/ABD/networks/unet.py'
target.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(root / 'ABD/code/networks/unet.py', target)
model = MRTANet(root, root / 'pvt_v2_b2.pth', num_labels=1).eval()
with torch.no_grad():
    x = torch.zeros(1, 3, 352, 352)
    outputs = model(x)
    assert model.predict(x).shape == (1, 1, 352, 352)
```

仅使用主分支时，构造模型时传入 `primary_only=True` 并调用 `model.predict(x)`。每个输出通道对应一个独立的前景概率。
