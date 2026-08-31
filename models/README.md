# Trained Model Checkpoints

Trained `.pth` model files are not stored directly in this GitHub repository (GitHub has a 100MB per-file limit, and ResNet50-based checkpoints exceed this).

## Available checkpoints

| Model | File | Size | Description |
|---|---|---|---|
| Fused Multi-Task (best) | `fused_multitask_model_best.pth` | ~96 MB | Best validation checkpoint, ResNet50 backbone |
| Fused Multi-Task (final) | `fused_multitask_model_final.pth` | ~96 MB | Final epoch checkpoint |
| Baseline - Brinjal | `baseline_Brinjal.pth` | ~96 MB | Single-crop baseline |
| Baseline - Capsicum | `baseline_Capsicum.pth` | ~96 MB | Single-crop baseline |
| Baseline - Cauliflower | `baseline_Cauliflower.pth` | ~96 MB | Single-crop baseline |
| Baseline - Tomato | `baseline_Tomato.pth` | ~96 MB | Single-crop baseline |
| Fused - EfficientNet-B0 | `fused_efficientnet_b0_best.pth` | ~19 MB | Backbone comparison |
| Fused - MobileNetV3-Large | `fused_mobilenet_v3_large_best.pth` | ~14 MB | Backbone comparison |

## Download

Model weights are hosted externally at:
`[Add your hosting link here — recommended options below]`

### Recommended hosting options
- **Hugging Face Hub** (free, versioned, designed for ML models): https://huggingface.co/new
- **Zenodo** (free, provides a DOI — good for academic citation): https://zenodo.org
- **Google Drive / OneDrive** (simplest, but no versioning)

## Loading a checkpoint

```python
import torch
from your_model_module import MultiTaskVegetableNet

model = MultiTaskVegetableNet(num_crops=4, max_classes_per_crop=11, backbone="resnet50", pretrained=False)
model.load_state_dict(torch.load("fused_multitask_model_best.pth", map_location="cpu"))
model.eval()
```
