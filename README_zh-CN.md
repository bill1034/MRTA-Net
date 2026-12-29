<div align="center">

# MRTA-Net

### Learning Reliable Representations for Ultrasound Segmentation with Markov Memory and Asymmetric Transport

[English](README.md) | [简体中文](README_zh-CN.md)

</div>

MRTA-Net 使用有标注和无标注的超声图像学习分割乳腺病灶与胎儿解剖结构。训练时，模型记录不同区域的预测可靠性，据此选择互教和区域置换的监督信号。推理时只使用主分支，为每个标签输出一张前景概率图。

![MRTA-Net 整体架构](mrta-net-framework.svg)

## 训练流程

| 阶段 | 监督方式 | 对应实现 |
| --- | --- | --- |
| A | 两个分支使用有标签图像的弱增强视图，学习证据预测和边界定位。 | [网络](mrta/models/network.py)、[损失函数](mrta/training/losses.py) |
| B | 加入有标签强增强视图并收集区域观测。对无标签图像，用一个分支的弱增强预测监督另一分支的强增强预测。 | [EMRM](docs/emrm.pdf)、[ATC 互教](docs/atc.pdf) |
| C | 加入置换视图监督，并对原始弱增强视图的特征进行运输对齐。 | [PBRD](docs/pbrd.pdf)、[ATC 特征运输](docs/atc.pdf) |

## 组件接口

- [EMRM](mrta/training/markov_patch_bank.py) 在 4 × 4 网格上汇总五项观测。每个标签使用稳定的记忆键，例如 `(collection, "sample_id:channel_id", patch_index)`。当前损失读取已保存的后验。调用 `observe` 暂存观测，优化步骤结束后调用 `commit(step, successful)`。跳过更新时丢弃暂存观测。
- [PBRD](mrta/training/bayesian_displacement.py) 在同一图像的两个增强视图间分别选择两个方向的区域。标注样本采用策略 I，无标注样本采用策略 R。区域索引按 `(批内序号, 接收区域, 来源区域)` 排列。图像、目标和权重同步更新，空列表保留对应视图原样。
- [ATC](mrta/training/entropic_ot.py) 在分支互教时停止弱增强伪目标的梯度。特征运输读取主分支解码器和辅助分支编码器的 `features["s8"]`，分别将 128 通道投影至 32 通道。Sinkhorn 迭代求解运输计划，损失按含有选中位置的图像平均运输成本。

## 运行示例

在独立的 Python 3.11 环境中执行以下命令。[组件示例](examples/component_demo.py) 仅使用合成张量，检查记忆更新、区域置换和投影梯度，无需下载外部模型。

```bash
git clone https://github.com/bill1034/MRTA-Net.git
cd MRTA-Net
python -m pip install -r requirements.txt
python -m examples.component_demo
```

运行[网络示例](examples/inference.py)前，在仓库根目录执行以下命令，使用新建的同级目录存放上游依赖。

```bash
git clone https://github.com/SLDGroup/EMCAD.git ../deps/source_context/EMCAD
git -C ../deps/source_context/EMCAD checkout 26c9c31f731f749b62c5fe83f44376dac75f3aa8
git clone https://github.com/chy-upc/ABD.git ../deps/ABD
git -C ../deps/ABD checkout 4efd525e052c6e3601c29c1abaa4648de81cf206
python -c "from pathlib import Path; import shutil; dst = Path('../deps/source_context/ABD/networks'); dst.mkdir(parents=True, exist_ok=True); shutil.copyfile('../deps/ABD/code/networks/unet.py', dst / 'unet.py')"
```

将 [PVTv2-B2 初始化权重](https://github.com/whai362/PVT/releases/tag/v2) 放入 `../deps/pvt_v2_b2.pth`。也可用 `--root` 和 `--weights` 指定其他路径。

```bash
python -m examples.inference
python -m examples.inference --both-branches --labels 2
```

第一条命令设置 `primary_only=True` 并调用 `model.predict(image)`，第二条额外检查双分支输出。输入 RGB 张量形状为 `[B, 3, 352, 352]`。最精细的证据头为每个标签输出两个 logit，经[证据归一化](mrta/models/evidential.py)得到形状为 `[B, L, 352, 352]` 的独立前景概率。示例使用尚未训练的分割头，仅检查输出形状和取值范围。

## 论文结果

固定数据划分下五个随机种子的均值 ± 样本标准差。除归一化 HD95 外，其他指标均以百分数表示。

| Dataset | Dice ↑ | IoU ↑ | Sensitivity ↑ | nHD95 ↓ | NSD ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| BUS-BRA | 88.44 ± 0.25 | 80.98 ± 0.32 | 90.56 ± 0.85 | 0.0339 ± 0.0009 | 77.47 ± 0.49 |
| BrEaST | 75.28 ± 1.50 | 64.39 ± 1.70 | 89.68 ± 1.41 | 0.0761 ± 0.0085 | 55.09 ± 1.76 |
| BUS-UCLM | 73.97 ± 2.15 | 69.41 ± 2.74 | 59.13 ± 2.81 | 0.0851 ± 0.0280 | 61.28 ± 5.57 |
| FETUS | 76.17 ± 0.87 | 65.29 ± 1.06 | 85.51 ± 0.95 | 0.0295 ± 0.0027 | 77.00 ± 1.49 |

单张 352 × 352 RGB 图像的主分支推理开销为乳腺任务 26.77 M 参数、22.73 GFLOPs，胎儿任务 26.79 M 参数、22.78 GFLOPs。一次乘加按两次浮点运算计。

## 发布范围

仓库提供模型、组件函数和合成示例。训练循环、阶段调度、数据加载器、数据集、标注、划分及训练后的权重均未公开。复现表中结果还需要这些资源。

## 引用

Jiachen Yuan, Camilla Fazi, Federica Fontanella, and Netzahualcoyotl Hernandez-Cruz. *Learning Reliable Representations for Ultrasound Segmentation with Markov Memory and Asymmetric Transport*. Manuscript in preparation.

## 致谢

主分支使用 [PVTv2](https://github.com/whai362/PVT) 和 [EMCAD](https://github.com/SLDGroup/EMCAD)，辅助分支使用 [ABD](https://github.com/chy-upc/ABD) 中的 U-Net。请遵守各上游项目的使用条款。
