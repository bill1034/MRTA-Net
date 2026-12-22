<div align="center">

# MRTA-Net

### Learning Reliable Representations for Ultrasound Segmentation with Markov Memory and Asymmetric Transport

[English](README.md) | [简体中文](README_zh-CN.md)

</div>

![MRTA-Net](mrta-net-framework.svg)

MRTA-Net learns ultrasound segmentation from labeled and unlabeled images. The primary branch predicts foreground probabilities. The auxiliary branch supplies a second view of the anatomy during training.

## Model code

| Component | Implementation |
| --- | --- |
| Branches and evidential heads | [Network](mrta/models/network.py) and [evidence](mrta/models/evidential.py) |
| Evidential Markov Reliability Memory | [Patch observations and state updates](mrta/training/markov_patch_bank.py) |
| Posterior-guided Bidirectional Region Displacement | [Pair selection and synchronized exchange](mrta/training/bayesian_displacement.py) |
| Asymmetric Transport Co-learning | [Feature transport](mrta/training/entropic_ot.py) and [loss primitives](mrta/training/losses.py) |

This release contains the model and component functions. The training loop, data, annotations, splits, experiment outputs and trained checkpoints are excluded. The caller manages component scheduling and memory updates. Memory keys accept a user-defined collection name, a sample identifier and a patch index.

## Quick start

Use Python 3.11 in a clean environment. Run from the repository root. The wrappers verify upstream files by SHA-256. Keep their original line endings and follow the respective [EMCAD](https://github.com/SLDGroup/EMCAD) and [ABD](https://github.com/chy-upc/ABD) terms.

```bash
python -m pip install torch==2.7.0 torchvision==0.22.0 timm==0.9.16 numpy==1.26.4
git -c core.autocrlf=false clone https://github.com/SLDGroup/EMCAD.git ../deps/source_context/EMCAD
git -C ../deps/source_context/EMCAD -c core.autocrlf=false checkout 26c9c31f731f749b62c5fe83f44376dac75f3aa8
git -c core.autocrlf=false clone https://github.com/chy-upc/ABD.git ../deps/ABD
git -C ../deps/ABD -c core.autocrlf=false checkout 4efd525e052c6e3601c29c1abaa4648de81cf206
```

Place the [PVTv2-B2 initialization weights](https://github.com/whai362/PVT/releases/tag/v2) in `../deps/pvt_v2_b2.pth`. This synthetic example verifies shapes. The segmentation heads are untrained.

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

Use `primary_only=True` with `model.predict(x)` for the inference path. Each output channel gives an independent foreground probability.
