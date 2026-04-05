# SEGS-iVR: Semantic Editable Gaussian Splatting for inverse Volume Rendering

## Description

SEGS-iVR is a 3D Gaussian Splatting system for semantic-level interactive visualization of volumetric data, featuring a two-stage training pipeline (SH → Emission) designed for Unity VR deployment. This project is built upon [iVR-GS](https://github.com/TouKaienn/iVR-GS), extending it with semantic editing, emission-based rendering, and Unity VR export capabilities.

For the Unity VR rendering frontend, see [UnityGS-VR-NLI](https://github.com/NickEra/UnityGS-VR-NLI).

## Setup

```bash
git clone --recursive https://github.com/NickEra/SEGS-iVR.git
cd SEGS-iVR
conda env create --file environment.yml
conda activate segs-ivr
```
We recommend compiling the CUDA extensions with CUDA 11.8 and torch >= 2.1.2.
```bash
pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 --index-url https://download.pytorch.org/whl/cu118
pip install -e submodules/diff-gaussian-rasterization
pip install -e submodules/simple-knn
```

## Acknowledgement

We sincerely thank the open-source community for their invaluable contributions. This project is made possible thanks to the following outstanding projects:
- [iVR-GS](https://github.com/TouKaienn/iVR-GS)
- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
- [Relightable3DGaussian](https://github.com/NJU-3DV/Relightable3DGaussian)
- [NLI4VolVis](https://github.com/KuangshiAi/NLI4VolVis)
