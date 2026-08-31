# Dataset Access

The raw image dataset (15,449 images across Brinjal, Capsicum, Cauliflower, and Tomato) is not included directly in this repository due to size constraints.

## Option 1: Kaggle Dataset (recommended)

The fused dataset used in this study is hosted on Kaggle:
`[Add your Kaggle dataset link here, e.g., kaggle.com/datasets/<your-username>/multi-crop-vegetable-disease-dataset]`

## Option 2: Manual organization

If using your own images, organize them in this exact structure before running the fusion scripts:

```
Datasets/
├── Brinjal/
│   ├── Healthy Brinjal/
│   ├── Brinjal Fruit Cracking/
│   ├── Phomopsis Blight/
│   ├── Shoot and Fruit Borer/
│   └── Wet Rot/
├── Capsicum/
│   ├── RipeGOOD/
│   ├── RipeBAD/
│   ├── UnripeGOOD/
│   └── UnripeBAD/
├── Cauliflower/
│   ├── AlternariaLeafSpot/
│   ├── BacterialSoftRot/
│   ├── BlackLeg/
│   ├── BlackRot/
│   ├── CabbageAphidColony/
│   ├── CauliflowerMosaic/
│   ├── ClubRoot/
│   ├── DownyMildew/
│   ├── PowderyMildew/
│   ├── RingSpot/
│   └── WhiteRust/
└── Tomato/
    ├── Ripe/
    ├── Unripe/
    ├── Old/
    └── Damaged/
```

Each class folder should contain `.jpg`/`.jpeg`/`.png` images of that class.

## Running the fusion script

Once organized, run:
```bash
python scripts/fuse_datasets.py "path/to/Datasets" --out fused_dataset
```

This generates `fused_manifest.csv` and `label_mappings.json`, required by all downstream notebooks.
