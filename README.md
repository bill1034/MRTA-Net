<div align="center">

# MRTA-Net

### Learning Reliable Representations for Ultrasound Segmentation with Markov Memory and Asymmetric Transport

[English](README.md) | [简体中文](README_zh-CN.md)

</div>

MRTA-Net learns to segment breast lesions and fetal anatomy from labeled and unlabeled ultrasound images. During training, the model tracks which regions provide reliable supervision. At inference, a PVTv2 encoder and an EMCAD decoder predict one foreground probability map per label.

![MRTA-Net architecture](mrta-net-framework.svg)

## Training

| Stage | Supervision | Component |
| --- | --- | --- |
| A | Train both branches on weakly augmented labeled images with evidential and boundary losses. | [Network](mrta/models/network.py) and [losses](mrta/training/losses.py) |
| B | Add strong views of labeled images. Collect patch observations and use each branch's weak predictions to teach the opposite branch on strong unlabeled views. | [EMRM](docs/emrm.pdf) and mutual supervision in [ATC](docs/atc.pdf) |
| C | Add supervision on displaced views and align features from the original weak views. | [PBRD](docs/pbrd.pdf) and feature transport in [ATC](docs/atc.pdf) |

### Component interfaces

- [Evidential Markov Reliability Memory](mrta/training/markov_patch_bank.py) pools five observations over a 4 × 4 grid. For each label, use a stable key such as `(collection, "sample_id:channel_id", patch_index)`. Read the stored posterior for the current loss. Queue observations with `observe` and call `commit(step, successful)` after the optimizer step. A skipped step discards pending observations.
- [Posterior-guided Bidirectional Region Displacement](mrta/training/bayesian_displacement.py) selects compatible source and receiving patches within one image. Use policy I for labeled images and R for unlabeled images. Select each direction independently. The tuple order is `(batch_index, receiving_patch, source_patch)`. An empty list leaves that view unchanged.
- [Asymmetric Transport Co-learning](mrta/training/entropic_ot.py) pairs detached weak targets with strong predictions from the opposite branch. The transport term uses the primary decoder and auxiliary encoder features under `features["s8"]`. Each projection maps 128 channels to 32. Sinkhorn iterations estimate the plan, and the loss averages the resulting transport costs over images with selected tokens.

## Run the examples

Use Python 3.11 in a clean environment. The [component example](examples/component_demo.py) uses synthetic tensors and runs without external model files. It checks memory updates, patch transfer and gradients through the two feature projections.

```bash
git clone https://github.com/bill1034/MRTA-Net.git
cd MRTA-Net
python -m pip install -r requirements.txt
python -m examples.component_demo
```

For the [network example](examples/inference.py), prepare the upstream implementations in a new sibling directory. Run these commands from the repository root.

```bash
git clone https://github.com/SLDGroup/EMCAD.git ../deps/source_context/EMCAD
git -C ../deps/source_context/EMCAD checkout 26c9c31f731f749b62c5fe83f44376dac75f3aa8
git clone https://github.com/chy-upc/ABD.git ../deps/ABD
git -C ../deps/ABD checkout 4efd525e052c6e3601c29c1abaa4648de81cf206
python -c "from pathlib import Path; import shutil; dst = Path('../deps/source_context/ABD/networks'); dst.mkdir(parents=True, exist_ok=True); shutil.copyfile('../deps/ABD/code/networks/unet.py', dst / 'unet.py')"
```

Place the [PVTv2-B2 initialization weights](https://github.com/whai362/PVT/releases/tag/v2) at `../deps/pvt_v2_b2.pth`. Use `--root` and `--weights` to specify other locations.

```bash
python -m examples.inference
python -m examples.inference --both-branches --labels 2
```

The first command runs `model.predict(image)` with `primary_only=True`. The second also checks both branches. For an RGB tensor of shape `[B, 3, 352, 352]`, the finest evidential head produces two logits per label. [Evidence normalization](mrta/models/evidential.py) gives independent foreground probabilities of shape `[B, L, 352, 352]`. The example uses untrained segmentation heads and checks output shapes and ranges.

## Results

The manuscript reports mean ± sample standard deviation over five training seeds with fixed partitions. All metrics are percentages except normalized HD95.

| Dataset | Dice ↑ | IoU ↑ | Sensitivity ↑ | nHD95 ↓ | NSD ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| BUS-BRA | 88.44 ± 0.25 | 80.98 ± 0.32 | 90.56 ± 0.85 | 0.0339 ± 0.0009 | 77.47 ± 0.49 |
| BrEaST | 75.28 ± 1.50 | 64.39 ± 1.70 | 89.68 ± 1.41 | 0.0761 ± 0.0085 | 55.09 ± 1.76 |
| BUS-UCLM | 73.97 ± 2.15 | 69.41 ± 2.74 | 59.13 ± 2.81 | 0.0851 ± 0.0280 | 61.28 ± 5.57 |
| FETUS | 76.17 ± 0.87 | 65.29 ± 1.06 | 85.51 ± 0.95 | 0.0295 ± 0.0027 | 77.00 ± 1.49 |

For one 352 × 352 RGB input, the primary branch uses 26.77 M parameters and 22.73 GFLOPs for breast segmentation, and 26.79 M parameters and 22.78 GFLOPs for fetal segmentation. Each multiply and accumulate counts as two floating-point operations.

## Release scope

This repository contains the network, component functions and synthetic examples. The training loop, stage scheduling, data loaders, datasets, annotations, splits and trained checkpoints are excluded. Reproducing the table requires those additional resources.

## Citation

Jiachen Yuan, Camilla Fazi, Federica Fontanella, and Netzahualcoyotl Hernandez-Cruz. *Learning Reliable Representations for Ultrasound Segmentation with Markov Memory and Asymmetric Transport*. Manuscript in preparation.

## Acknowledgements

The primary branch uses [PVTv2](https://github.com/whai362/PVT) and [EMCAD](https://github.com/SLDGroup/EMCAD). The auxiliary U-Net comes from [ABD](https://github.com/chy-upc/ABD). Please follow the terms of each upstream project.
