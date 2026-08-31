# Fused Multi-Crop Vegetable Identification, Infestation Detection & Classification

A hierarchical multi-task deep learning framework for automated vegetable identification and condition classification (disease, infestation, ripeness, and physical damage) across four heterogeneously-labeled crop datasets: Brinjal, Capsicum, Cauliflower, and Tomato.

## Overview

This repository accompanies the study investigating whether fusing multiple crop datasets with heterogeneous label semantics into a single hierarchical multi-task model improves condition classification accuracy compared to independently-trained single-crop models — particularly for data-scarce classes.

**Architecture:** Shared ResNet50 backbone with two task-specific heads:
- **Head 1** — Crop identification (Brinjal / Capsicum / Cauliflower / Tomato)
- **Head 2** — Crop-specific condition classification (disease / infestation / ripeness / damage)

## Dataset

| Crop | Images | Classes | Label Type |
|---|---|---|---|
| Brinjal | 1,823 | 5 | Disease / physical damage |
| Capsicum | 5,243 | 4 | Ripeness x quality |
| Cauliflower | 1,159 | 11 | Disease / infestation |
| Tomato | 7,224 | 4 | Ripeness / damage / age |
| **Total** | **15,449** | **24** | Heterogeneous |

**Note:** Raw image data is not included in this repository due to size. See `data/README.md` for dataset access instructions.

## Repository Structure

```
scripts/        Standalone Python scripts (dataset fusion, structure checking)
notebooks/       Kaggle/Jupyter notebooks for the full pipeline, in execution order
results/         Generated figures and tables from the study
models/          Instructions to download trained model checkpoints
```

## Reproduction Steps

1. **Set up environment**
   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare dataset**
   - Download/organize your dataset as: `Datasets/<Crop>/<Class>/*.jpg`
   - See `data/README.md` for details

3. **Run the pipeline** (in order, on a GPU-enabled environment — Kaggle/Colab recommended)
   - `notebooks/01_dataset_fusion_and_training.ipynb` — builds fused manifest, trains fused multi-task model + single-crop baselines
   - `notebooks/02_baseline_comparison.ipynb` — evaluates fused vs. baseline per crop (if not already covered in 01)
   - `notebooks/03_statistical_validation.ipynb` — repeated-seed statistical validation (5 seeds)
   - `notebooks/04_evaluation_and_figures.ipynb` — generates all 13 figures and remaining tables (confusion matrices, ROC-AUC, t-SNE, Grad-CAM, backbone comparison, etc.)

4. **Outputs**
   - Trained models: `.pth` files (see `models/README.md` for hosting/download links — too large for direct GitHub storage)
   - Figures: `results/figures/fig1.png` – `fig13.png`
   - Tables: `results/tables/table1.csv` – `table7.csv`

## Key Results

| Metric | Value |
|---|---|
| Fused model overall condition accuracy | 91.8% → 98.6% (epochs 1→best) |
| Best single-crop accuracy (fused) | Capsicum: 99.24% |
| Cauliflower fusion improvement (5-seed validated) | +1.07% (p=0.129, not significant) |
| Best efficiency backbone | MobileNetV3-Large (98.04% acc, 14.39MB, 6.45ms/img) |

Full results and discussion available in the accompanying manuscript.

## Requirements

- Python 3.10+
- PyTorch, torchvision
- pandas, scikit-learn, matplotlib, seaborn
- GPU recommended (all experiments run on Kaggle GPU T4 x2)

See `requirements.txt` for exact versions.

## Citation

If you use this code or methodology, please cite:
```
[Add your citation once published]
```

## License

[Choose a license — e.g., MIT, Apache 2.0 — see LICENSE file]

## Contact

[Your name / email / institution]
