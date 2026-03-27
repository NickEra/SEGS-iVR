# SEGS-iVR: Semantic Editable Gaussian Splatting for inverse Volume Rendering

SEGS-iVR is a 3D Gaussian Splatting system for semantic-level interactive visualization of volumetric data, with a two-stage training pipeline (SH → Emission) designed for Unity VR deployment.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  Training Pipeline                                          │
│                                                             │
│  Stage 1 (iter 1 ~ emission_start_iter):                    │
│    Standard SH mode → learns geometry + appearance          │
│                                                             │
│  Stage 2 (iter emission_start_iter+1 ~ end):                │
│    SH DC → emission initialization                          │
│    Freeze geometry, fine-tune emission + normal + opacity   │
│                                                             │
│  save_ply_unity() → 252 bytes/vertex, Unity-aligned         │
├─────────────────────────────────────────────────────────────┤
│  merge_and_export.py --unity_format                         │
│  Merge components → unified_scene.ply + semantic_dict.json  │
├─────────────────────────────────────────────────────────────┤
│  Unity Rendering                                            │
│                                                             │
│  Mode 0 (emission-only):  color = emission × tint           │
│  Mode 1 (palette shading): + Blinn-Phong from normal        │
│  Fallback: standard SH path (backward compat)               │
└─────────────────────────────────────────────────────────────┘
```

## Installation

### Prerequisites
- Python 3.9+
- CUDA 11.8+
- PyTorch 2.1.2+

### Setup

```bash
# Clone repository
git clone <repo-url> SEGS-iVR
cd SEGS-iVR

# Install dependencies
pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

# Build CUDA extensions
pip install -e submodules/diff-gaussian-rasterization
pip install -e submodules/simple-knn
```

## Usage

### Training

#### Standard SH Training
```bash
python train.py \
    -s Data/carp/TF00 \
    -m output/carp/TF00/3dgs \
    --type render \
    --iterations 30000
```

#### Phong Material Training
```bash
python train.py \
    -s Data/carp/TF00 \
    -m output/carp/TF00/3dgs \
    --type phong \
    --iterations 30000 \
    --lambda_phong 1.0
```

#### Two-Stage Emission Training (for Unity VR)
```bash
python train.py \
    -s Data/carp/TF00 \
    -m output/carp/TF00/3dgs \
    --type emission \
    --iterations 35000 \
    --emission_start_iter 30000 \
    --semantic_config configs/carp.yaml \
    --semantic_name "head" \
    --semantic_id 0 \
    --resolution 512 \
    --lambda_normal_render_depth 0.01 \
    --lambda_normal_smooth 0.005 \
    --lambda_emission_smooth 0.002
```

### Multi-Component Merge & Export

```bash
python merge_and_export.py \
    --config configs/carp.yaml \
    --model_root output/carp \
    --output_dir output/carp/unified_carp \
    --iteration 35000 \
    --unity_format
```

### Unity Import

1. Open `Tools > Gaussian Splats > Create GaussianSplatAsset`
2. Input PLY: `unified_scene.ply`
3. Color format: **Float16x4** (recommended)
4. SH format: **Cluster4k** (all-zero rest compresses to ~0)
5. Drag `semantic_dict.json` onto SemanticController inspector

## Project Structure

```
SEGS-iVR/
├── arguments/           # CLI parameter definitions
│   └── __init__.py      # ModelParams, PipelineParams, OptimizationParams
├── scene/               # Scene and Gaussian model management
│   ├── __init__.py      # Scene class
│   ├── gaussian_model.py # GaussianModel with emission support
│   ├── cameras.py       # Camera class
│   ├── dataset_readers.py # Blender/NeILF data loaders
│   ├── gamma_trans.py   # Learnable gamma correction
│   ├── light_trans.py   # Learnable light transform
│   ├── opacity_trans.py # Learnable opacity factor
│   └── palette_color.py # Learnable palette color
├── gaussian_renderer/   # Rendering pipelines
│   ├── __init__.py      # render_fn_dict registry
│   ├── render.py        # SH-based renderer
│   ├── neilf.py         # Blinn-Phong/NeILF renderer
│   ├── emission.py      # Emission stage renderer
│   ├── render_inverse.py # Inverse rendering
│   └── diff_rasterization.py # CUDA rasterizer wrapper
├── utils/               # Utility modules
│   ├── loss_utils.py    # SSIM, bilateral smooth
│   ├── general_utils.py # Quaternion ops, activations
│   ├── graphics_utils.py # Geometry, projection
│   ├── sh_utils.py      # Spherical harmonics
│   ├── image_utils.py   # Depth vis, PSNR
│   ├── camera_utils.py  # Camera loading
│   └── system_utils.py  # I/O, timing
├── configs/             # Semantic YAML configs
│   ├── carp.yaml
│   ├── combustion.yaml
│   └── supernova.yaml
├── lpipsPyTorch/        # LPIPS perceptual loss
├── submodules/          # CUDA extensions
│   ├── diff-gaussian-rasterization/
│   └── simple-knn/
├── train.py             # Main training script
├── render.py            # Composition rendering
├── inverse.py           # Inverse rendering
├── relighting.py        # Relighting
├── gui.py               # DearPyGui interactive viewer
├── merge_and_export.py  # Multi-component merge & export
├── semantic_config.py   # Semantic config parser
└── requirements.txt     # Dependencies
```

## Rendering Modes

| Mode | Color Model | Use Case |
|------|------------|----------|
| `render` | Spherical Harmonics (view-dependent) | Standard 3DGS |
| `phong` | Blinn-Phong BRDF | Material editing |
| `emission` | Two-stage (SH→Emission) | Unity VR deployment |

## Output Format

### Emission PLY (Unity-aligned, 252 bytes/vertex)

| Field | Type | Bytes |
|-------|------|-------|
| position (xyz) | 3×f32 | 12 |
| normal (xyz) | 3×f32 | 12 |
| SH DC (emission encoded) | 3×f32 | 12 |
| SH rest (zeros) | 45×f32 | 180 |
| opacity | f32 | 4 |
| scale | 3×f32 | 12 |
| rotation | 4×f32 | 16 |
| semantic_id | i32 | 4 |
| **Total** | | **252** |

## Semantic Configuration

See `configs/carp.yaml` for an example with components, groups, and guided tours.

## Acknowledgements

Built upon:
- [iVR-GS](https://github.com/TouKaienn/iVR-GS) - Inverse Volume Rendering with Gaussian Splatting
- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) - Original 3DGS
