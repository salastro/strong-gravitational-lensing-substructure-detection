# Strong Gravitational Lensing Substructure Detection

This project explores **gravitational lensing substructure classification** using deep learning on `.npy` image data.

The workflow is implemented in a single notebook: **deeplense.ipynb**.

## Overview

The notebook includes:
- Dataset download (Google Drive via `gdown`) and extraction
- Dataset inspection and statistics
- Exploratory Data Analysis (EDA)
  - Class/split balance
  - Shape and intensity analysis
  - Pixel distribution KDE
  - PCA projection
  - FFT and center-of-mass (CoM) shift analyses
- Model training and evaluation from scratch for:
  - **LeNet-5**
  - **ResNet34**
  - **EfficientNet-B0**
- Validation predictions, qualitative error analysis, and confusion summaries

## Gravitational Lensing Primer

Gravitational lensing is a prediction of general relativity: mass curves spacetime, and light follows those curves. In this project, a foreground galaxy (the **lens**) bends light from a distant background source. If alignment is strong enough, this creates arcs, multiple images, or an Einstein ring.

### Why it matters for dark matter

Strong lensing is extremely sensitive to the lens mass distribution. Small perturbations in mass (even dark, non-luminous clumps) can alter image brightness, arc shape, and image positions. This makes lensing a direct probe of dark matter substructure.

### Main lensing regimes

- **Strong lensing**: multiple resolved images/arcs/rings.
- **Weak lensing**: small statistical shear of many background galaxies.
- **Microlensing**: temporary magnification from compact objects, usually without resolved image splitting.

## What the Three Classes Represent

The dataset labels map to three physical scenarios:

- **`no`** (no substructure):
  - Baseline smooth halo (approximately elliptical mass model).
  - Produces regular, smooth arcs/rings expected from a clean macro lens.

- **`sphere`** (subhalo-like compact perturbation):
  - Represents localized, gravitationally bound clumps embedded in the host halo.
  - Causes local lensing anomalies near affected arc regions (brightness/position perturbations, local kinks).

- **`vort`** (vortex-like distributed perturbation):
  - Represents a more exotic, rotational/distorted substructure pattern.
  - Expected to produce broader shear/twist-like distortions rather than a single compact anomaly.

These classes correspond to increasing structural complexity in the lens potential and therefore increasingly non-smooth arc morphology.

## Why Use Multiple CNN Architectures

The notebook compares models with different inductive biases:

- **LeNet-5**: compact baseline CNN; useful for sanity checks and fast iteration.
- **ResNet34**: deeper residual architecture; captures richer non-linear morphology with more stable optimization.
- **EfficientNet-B0**: parameter-efficient modern CNN; balances accuracy and compute through compound scaling.

Using all three helps test whether performance gains come from model capacity, optimization stability, or feature efficiency.

## Dataset Layout

After download and unzip, data is expected under:

```text
./dataset/
  train/
    no/
    sphere/
    vort/
  val/
    no/
    sphere/
    vort/
```

Each sample is a `.npy` file (single-channel image tensor expected by the models).

## Requirements

Python 3.10+ recommended.

Install dependencies:

```bash
pip install numpy pandas matplotlib seaborn scipy tqdm torch gdown ipywidgets
```

## Quick Start

1. Open `deeplense.ipynb` in VS Code or Jupyter.
2. Run cells in order from top to bottom.
3. The notebook can download the dataset automatically using the provided Google Drive ID.
4. Adjust config values near the top of the notebook if needed:
   - `USE_SUBSET`
   - `MAX_FILES_PER_SPLIT_CLASS`
   - `BATCH_SIZE`
   - `NUM_EPOCHS` (set separately for each architecture section)

## Training Details (Current, to be updated)

- **LeNet-5**: 50 epochs
- **ResNet34**: 100 epochs
- **EfficientNet-B0**: 150 epochs
- Optimizers: `AdamW` / `Adam`
- LR scheduler: `ReduceLROnPlateau`
- Loss: `CrossEntropyLoss`
- Classes: `no`, `sphere`, `vort`

## Notes

- This repository is currently notebook-centric (`deeplense.ipynb`).
- Ensemble/comparison sections are scaffolded in the notebook and can be expanded for final benchmarking.