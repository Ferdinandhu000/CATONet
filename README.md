# Code Usage Guide (EN)

## Overview

This repository provides the **full codebase** for the paper:

**"Cross-Attentive Spatiotemporal Neural Operators for Sparse-Sensor Flow Field Reconstruction"**

## Abstract

Reconstructing complete spatiotemporal flow fields from sparse sensor measurements is a critical engineering challenge across environmental monitoring, industrial process control, and digital twins. Existing methods rarely address the spatial irregularity of sensor layouts and the temporal irregularity of query times within a single formulation. In this work, we propose CATONet, a cross-attentive spatiotemporal neural operator that learns the mapping from sparse, temporally discrete sensor observations to full-domain flow field reconstructions at arbitrary query times. The proposed framework features three key components: a DeepONet-inspired architecture that separately encodes the spatial fields from sparse observations and the temporal coordinates; a query-conditioned temporal cross-attention that fuses the two according to the target time; and a dynamic mean-residual learning strategy that separates the background field from the high-frequency fluctuations. Experiments on turbulent channel flow and wind-turbine wake datasets demonstrate that CATONet consistently improves temporal interpolation and extrapolation, reducing the mean absolute error by up to 11.4% relative to its corresponding neural-operator backbone and by up to 8.0% relative to the strongest competing baseline. CATONet also maintains stable reconstruction performance under measurement noise, sensor dropout, and varying sensor counts, highlighting its practical applicability for real-world engineering monitoring and digital twin applications.

## Codebase Structure

```text
CATONet/
├── cli/
│   ├── train.py                  # Train a model from a YAML configuration
│   └── evaluate.py               # Evaluate a checkpoint on the test split
├── cfd/
│   ├── dataset.py                # Dataset preprocessing and loading
│   ├── embedding.py              # Voronoi, SoftVoronoi, Mask, and Vector embeddings
│   └── sensors.py                # LHS and WakeShearLHS sensor placement
├── common/
│   ├── functional.py             # Numerical helper functions
│   ├── plotting.py               # Reconstruction plotting utilities
│   └── training.py               # Logging and checkpoint utilities
├── model/
│   ├── flronet.py                # CATONet, FLRONet, FNO, and AFNO implementations
│   ├── transolver2D.py           # Transolver implementation
│   ├── Embedding.py              # Positional embedding helpers
│   └── Physics_Attention.py      # Physics-attention layers
├── worker/
│   └── workers.py                # Trainer and predictor implementations
├── config_turbulent.yaml         # Turbulent-flow configuration
├── config_turbine.yaml           # Wind-turbine-wake configuration
├── environment_linux.yaml        # Conda environment definition
└── requirements.txt              # Python package requirements
```

## Dataset

The two dataset archives can be downloaded from Baidu Netdisk:

1. [Turbulent Flow Dataset download](https://pan.baidu.com/s/1xL7utYGNVTxgiDGlcxv64w?pwd=rthx) (password: `rthx`)
2. [Turbine Wake Dataset download](https://pan.baidu.com/s/1vBerGBjN5o0vv8oXT_mWoQ?pwd=3hmg) (password: `3hmg`)

Download both archives, then extract `turbulent_data.zip` and `turbine_data.zip` into the `data/` directory. The required directory structure is:

```text
data/
├── turbulent/
│   └── data/
│       ├── train/
│       │   └── train_data.npy
│       ├── val/
│       │   └── val_data.npy
│       └── test/
│           └── test_data.npy
└── turbine/
    └── data/
        ├── train/
        │   └── train_data.npy
        ├── val/
        │   └── val_data.npy
        └── test/
            └── test_data.npy
```

## Environment Configuration

Create the Conda environment:

```bash
conda env create -f environment_linux.yaml
conda activate CATONet
```

Or install the required packages in an existing Python environment:

```bash
pip install -r requirements.txt
```

The current implementation requires a CUDA-enabled PyTorch installation and an NVIDIA GPU.

## Train Model

Run the turbulent-flow experiment:

```bash
python cli/train.py --config config_turbulent.yaml
```

Run the wind-turbine-wake experiment:

```bash
python cli/train.py --config config_turbine.yaml
```

Checkpoints are saved in `.checkpoints_config_turbulent/` or `.checkpoints_config_turbine/`, according to the configuration file used.

## Evaluate Model

First, set `evaluate.from_checkpoint` in the corresponding YAML file to the checkpoint that you want to evaluate. Then run:

```bash
python cli/evaluate.py --config config_turbulent.yaml
```

or:

```bash
python cli/evaluate.py --config config_turbine.yaml
```

The evaluation script reports average RMSE, MAE, and relative L2 error on the test set.

## For Other Baseline Models

Set `architecture.model_name` in a YAML configuration to one of the following values:

- `catonet-afno`
- `catonet-transolver`
- `flronet-fno`
- `fno`
- `afno`
- `transolver`

The remaining dataset and training settings can be kept unchanged for a baseline comparison.
