"""
Dataset Fusion Script — Multi-Crop Hierarchical Dataset
---------------------------------------------------------
Fuses Brinjal / Capsicum / Cauliflower / Tomato into ONE unified dataset with
TWO label levels, enabling a genuine multi-task learning setup:

    Level 1 (crop_label)  : which vegetable   -> {Brinjal, Capsicum, Cauliflower, Tomato}
    Level 2 (class_label) : crop-specific condition/disease/ripeness class

This mirrors how the model would actually be used in the field (crop unknown
in advance), and lets you train a SINGLE shared-backbone model with two heads
instead of four disconnected classifiers -- this is the "fusion" that is
methodologically defensible for a paper, not just merging folders together.

STEP 1: Build a unified manifest CSV (image_path, crop, class, crop_id, class_id, global_id)
STEP 2: Create stratified train/val/test split (per crop+class, so rare classes aren't lost)
STEP 3: Provide a ready-to-use PyTorch Dataset class returning (image, crop_id, class_id)

Usage:
    python fuse_datasets.py "D:\\MITS\\28.08.26\\Datasets" --out fused_dataset

Requires: pandas, scikit-learn, pillow, torch, torchvision
    pip install pandas scikit-learn pillow torch torchvision
"""

import os
import sys
import json
import argparse
import pandas as pd
from collections import defaultdict

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def is_image(filename):
    return os.path.splitext(filename)[1].lower() in IMAGE_EXTS


# ---------------------------------------------------------------------------
# STEP 1: Build unified manifest
# ---------------------------------------------------------------------------
def build_manifest(root_path):
    records = []
    crop_folders = sorted(
        d for d in os.listdir(root_path)
        if os.path.isdir(os.path.join(root_path, d))
    )

    for crop in crop_folders:
        crop_path = os.path.join(root_path, crop)
        class_folders = sorted(
            d for d in os.listdir(crop_path)
            if os.path.isdir(os.path.join(crop_path, d))
        )
        for cls in class_folders:
            cls_path = os.path.join(crop_path, cls)
            for dirpath, _, filenames in os.walk(cls_path):
                for f in filenames:
                    if is_image(f):
                        records.append({
                            "image_path": os.path.join(dirpath, f),
                            "crop": crop,
                            "class": cls
                        })

    df = pd.DataFrame(records)
    if df.empty:
        print("No images found — check your root path.")
        sys.exit(1)

    # Build ID mappings
    crop_names = sorted(df["crop"].unique())
    crop2id = {c: i for i, c in enumerate(crop_names)}
    df["crop_id"] = df["crop"].map(crop2id)

    # class_id is LOCAL to each crop (0..N-1 within that crop) — needed for
    # crop-specific classification heads in the multi-task model
    class2id_per_crop = {}
    for crop in crop_names:
        classes = sorted(df.loc[df["crop"] == crop, "class"].unique())
        class2id_per_crop[crop] = {c: i for i, c in enumerate(classes)}

    df["class_id"] = df.apply(
        lambda r: class2id_per_crop[r["crop"]][r["class"]], axis=1
    )

    # global_id = a single fused label across ALL crop+class combinations
    # (useful if you ALSO want to report a flat 24-class baseline for comparison)
    global_names = sorted(df["crop"] + " :: " + df["class"])
    global2id = {g: i for i, g in enumerate(global_names)}
    df["global_label"] = df["crop"] + " :: " + df["class"]
    df["global_id"] = df["global_label"].map(global2id)

    mappings = {
        "crop2id": crop2id,
        "class2id_per_crop": class2id_per_crop,
        "global2id": global2id,
    }
    return df, mappings


# ---------------------------------------------------------------------------
# STEP 2: Stratified split (per crop+class so rare classes survive)
# ---------------------------------------------------------------------------
def stratified_split(df, train_frac=0.7, val_frac=0.15, seed=42):
    from sklearn.model_selection import train_test_split

    df["strata"] = df["crop"] + "__" + df["class"]
    splits = []

    for strata, group in df.groupby("strata"):
        n = len(group)
        if n < 3:
            # too few samples to split 3 ways — put all in train, warn
            g = group.copy()
            g["split"] = "train"
            splits.append(g)
            print(f"⚠ WARNING: '{strata}' has only {n} images — all assigned to train.")
            continue

        train_df, temp_df = train_test_split(
            group, train_size=train_frac, random_state=seed
        )
        val_size = val_frac / (1 - train_frac)
        val_df, test_df = train_test_split(
            temp_df, train_size=val_size, random_state=seed
        )
        train_df = train_df.copy(); train_df["split"] = "train"
        val_df = val_df.copy();     val_df["split"] = "val"
        test_df = test_df.copy();   test_df["split"] = "test"
        splits.extend([train_df, val_df, test_df])

    result = pd.concat(splits, ignore_index=True)
    result.drop(columns=["strata"], inplace=True)
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Fuse multi-crop datasets into one unified manifest.")
    parser.add_argument("root", help="Root folder containing Brinjal/Capsicum/Cauliflower/Tomato subfolders")
    parser.add_argument("--out", default="fused_dataset", help="Output folder for manifest + mappings")
    parser.add_argument("--train-frac", type=float, default=0.70)
    parser.add_argument("--val-frac", type=float, default=0.15)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    print("Building unified manifest...")
    df, mappings = build_manifest(args.root)
    print(f"Found {len(df)} images across {df['crop'].nunique()} crops, "
          f"{df['global_id'].nunique()} total classes.")

    print("Creating stratified train/val/test split...")
    df = stratified_split(df, args.train_frac, args.val_frac)

    manifest_path = os.path.join(args.out, "fused_manifest.csv")
    df.to_csv(manifest_path, index=False)
    print(f"✅ Manifest saved: {manifest_path}")

    mappings_path = os.path.join(args.out, "label_mappings.json")
    with open(mappings_path, "w", encoding="utf-8") as f:
        json.dump(mappings, f, indent=2)
    print(f"✅ Label mappings saved: {mappings_path}")

    # Split summary
    print("\nSplit summary:")
    print(df.groupby(["crop", "split"]).size().unstack(fill_value=0))

    print("\nDone. Use fused_manifest.csv with the FusedVegetableDataset class "
          "in fused_dataset_loader.py to start training.")


if __name__ == "__main__":
    main()
