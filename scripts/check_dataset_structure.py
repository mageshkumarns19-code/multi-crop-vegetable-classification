"""
Dataset Folder & Class Checker
--------------------------------
Scans a root dataset directory (e.g. D:\\MITS\\28.08.26) and reports:
  - Folder tree (crop -> class subfolders)
  - Number of images in each leaf folder
  - Total images per crop and overall
  - Basic image sanity check (corrupt/unreadable files) [optional]

Usage:
    python check_dataset_structure.py "D:\\MITS\\28.08.26"

Requires: Pillow (optional, only for --check-corrupt)
    pip install pillow
"""

import os
import sys
import argparse
from collections import defaultdict

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def is_image(filename):
    return os.path.splitext(filename)[1].lower() in IMAGE_EXTS


def scan_dataset(root_path, check_corrupt=False):
    if not os.path.isdir(root_path):
        print(f"ERROR: '{root_path}' is not a valid directory.")
        sys.exit(1)

    summary = defaultdict(dict)   # {crop_folder: {class_folder: count}}
    corrupt_files = []
    grand_total = 0

    # Level 1: crop folders (Brinjal, Capsicum, Cauliflower, Tomato, ...)
    crop_folders = sorted(
        d for d in os.listdir(root_path)
        if os.path.isdir(os.path.join(root_path, d))
    )

    if not crop_folders:
        print(f"No subfolders found inside '{root_path}'.")
        return

    for crop in crop_folders:
        crop_path = os.path.join(root_path, crop)

        # Level 2: class folders (Healthy, Ripe, BlackRot_, etc.)
        class_folders = sorted(
            d for d in os.listdir(crop_path)
            if os.path.isdir(os.path.join(crop_path, d))
        )

        if not class_folders:
            # crop folder itself might directly contain images
            files = [f for f in os.listdir(crop_path) if is_image(f)]
            summary[crop]["(root)"] = len(files)
            grand_total += len(files)
            continue

        for cls in class_folders:
            cls_path = os.path.join(crop_path, cls)
            # count recursively in case there are further nested subfolders
            img_count = 0
            for dirpath, _, filenames in os.walk(cls_path):
                imgs = [f for f in filenames if is_image(f)]
                img_count += len(imgs)

                if check_corrupt:
                    from PIL import Image
                    for f in imgs:
                        fpath = os.path.join(dirpath, f)
                        try:
                            with Image.open(fpath) as im:
                                im.verify()
                        except Exception as e:
                            corrupt_files.append((fpath, str(e)))

            summary[crop][cls] = img_count
            grand_total += img_count

    # ---- Print report ----
    print("=" * 70)
    print(f"DATASET STRUCTURE REPORT: {root_path}")
    print("=" * 70)

    for crop, classes in summary.items():
        crop_total = sum(classes.values())
        print(f"\n📁 {crop}  (total: {crop_total} images, {len(classes)} classes)")
        max_len = max(len(c) for c in classes) if classes else 0
        for cls, count in sorted(classes.items(), key=lambda x: -x[1]):
            bar = "█" * min(50, count // max(1, crop_total // 50 or 1))
            print(f"   ├─ {cls.ljust(max_len)} : {count:>5} images  {bar}")

    print("\n" + "-" * 70)
    print(f"TOTAL CROPS      : {len(summary)}")
    print(f"TOTAL CLASSES    : {sum(len(v) for v in summary.values())}")
    print(f"TOTAL IMAGES     : {grand_total}")
    print("-" * 70)

    # Class imbalance check
    all_counts = [c for classes in summary.values() for c in classes.values()]
    if all_counts:
        print(f"\nMin class size   : {min(all_counts)}")
        print(f"Max class size   : {max(all_counts)}")
        print(f"Imbalance ratio  : {max(all_counts) / max(1, min(all_counts)):.2f}x")

    if check_corrupt:
        print(f"\nCorrupt/unreadable files found: {len(corrupt_files)}")
        for fpath, err in corrupt_files[:20]:
            print(f"   ⚠ {fpath}  -> {err}")
        if len(corrupt_files) > 20:
            print(f"   ... and {len(corrupt_files) - 20} more")

    # Optional: save as CSV
    csv_path = os.path.join(os.getcwd(), "dataset_summary.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("Crop,Class,ImageCount\n")
        for crop, classes in summary.items():
            for cls, count in classes.items():
                f.write(f"{crop},{cls},{count}\n")
    print(f"\n✅ Summary saved to: {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check dataset folder structure and image counts.")
    parser.add_argument("root", help="Path to root dataset folder (e.g. D:\\MITS\\28.08.26)")
    parser.add_argument("--check-corrupt", action="store_true",
                         help="Also verify each image can be opened (requires Pillow, slower)")
    args = parser.parse_args()

    scan_dataset(args.root, check_corrupt=args.check_corrupt)
