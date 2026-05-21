"""
Dataset Manager — Japanese Character Recognition (HuggingFace)
===============================================================
Download dan pisahkan dataset dari HuggingFace:
  Silviase/JPCharRecog → train / val / test

Penggunaan:
  python dataset_manager.py --action download   # Download + simpan ke disk
  python dataset_manager.py --action split      # Pisahkan ke train/val/test
  python dataset_manager.py --action info       # Lihat statistik
  python dataset_manager.py --action all        # Semua sekaligus
"""

import os
import sys
import json
import argparse
import random
import numpy as np
from pathlib import Path
from collections import Counter

# ─── Cek dependensi ───────────────────────────────────────────────
try:
    from datasets import load_dataset
    HF_OK = True
except ImportError:
    HF_OK = False
    print("[ERROR] 'datasets' belum terinstall.")
    print("  Install: pip install datasets")

try:
    import cv2
    CV2_OK = True
except ImportError:
    CV2_OK = False

try:
    from PIL import Image
    PIL_OK = True
except ImportError:
    PIL_OK = False

IMG_SIZE    = 64
DATASET_HF  = "Silviase/JPCharRecog"
DATASET_ROOT = Path("dataset")

# Rasio split
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}


# ─── Download dari HuggingFace ────────────────────────────────────
def download_dataset(save_raw=True, out_dir="dataset/raw"):
    """
    Download Silviase/JPCharRecog dari HuggingFace dan simpan
    sebagai gambar PNG per kelas ke dataset/raw/
    """
    if not HF_OK:
        sys.exit(1)

    print(f"\n[DL] Mengunduh dataset: {DATASET_HF}")
    print("     (Proses ini membutuhkan koneksi internet...)\n")

    # Load semua split yang tersedia di dataset ini
    ds = load_dataset(DATASET_HF)
    print(f"[OK] Dataset berhasil dimuat!")
    print(f"     Split tersedia: {list(ds.keys())}")

    # Gabungkan semua split menjadi satu pool dulu
    # agar kita bisa re-split dengan rasio sendiri
    all_images = []
    all_labels = []

    for split_name, split_data in ds.items():
        print(f"     {split_name}: {len(split_data)} sampel")

        # Cek nama kolom yang tersedia
        if split_name == list(ds.keys())[0]:
            print(f"     Kolom: {split_data.column_names}")

        for item in split_data:
            # Dataset ini punya kolom 'image' dan 'label'
            img = item.get("image") or item.get("img")
            lbl = item.get("label") or item.get("labels")
            if img is not None and lbl is not None:
                all_images.append(img)
                all_labels.append(int(lbl))

    print(f"\n  Total sampel terkumpul : {len(all_images)}")
    print(f"  Jumlah kelas           : {len(set(all_labels))}")

    # Simpan label mapping
    label_names = None
    for split_data in ds.values():
        feat = split_data.features.get("label")
        if feat and hasattr(feat, "names"):
            label_names = feat.names
            break

    if label_names:
        mapping = {i: name for i, name in enumerate(label_names)}
        print(f"  Contoh label           : {list(mapping.items())[:5]}...")
    else:
        mapping = {i: str(i) for i in set(all_labels)}
        print("  [WARN] Label names tidak ditemukan, pakai indeks numerik.")

    # Simpan metadata
    DATASET_ROOT.mkdir(parents=True, exist_ok=True)
    with open(DATASET_ROOT / "label_mapping.json", "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)
    print(f"  Label mapping disimpan : dataset/label_mapping.json")

    if not save_raw:
        return all_images, all_labels, mapping

    # Simpan gambar ke disk
    raw_dir = Path(out_dir)
    print(f"\n[SAVE] Menyimpan gambar ke: {raw_dir}")

    saved = 0
    for idx, (img, lbl) in enumerate(zip(all_images, all_labels)):
        class_dir = raw_dir / f"class_{lbl:03d}"
        class_dir.mkdir(parents=True, exist_ok=True)

        # Simpan info kelas sekali saja
        info_file = class_dir / "class_info.json"
        if not info_file.exists():
            info = {"index": lbl, "char": mapping.get(lbl, str(lbl))}
            with open(info_file, "w", encoding="utf-8") as f:
                json.dump(info, f, ensure_ascii=False, indent=2)

        # Simpan gambar
        out_path = class_dir / f"sample_{idx:06d}.png"
        if not out_path.exists():
            if PIL_OK and isinstance(img, Image.Image):
                img_gray = img.convert("L").resize((IMG_SIZE, IMG_SIZE))
                img_gray.save(out_path)
            elif CV2_OK and isinstance(img, np.ndarray):
                img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                cv2.imwrite(str(out_path), img_resized)
            saved += 1

        if (idx + 1) % 500 == 0:
            print(f"  Progress: {idx+1}/{len(all_images)} gambar...")

    print(f"\n[OK] {saved} gambar disimpan ke {raw_dir}")
    return all_images, all_labels, mapping


# ─── Split Dataset ────────────────────────────────────────────────
def split_dataset(source_dir="dataset/raw", seed=42,
                  train=0.70, val=0.15, test=0.15):
    """
    Pisahkan dataset dari source_dir ke train/val/test
    dengan distribusi seimbang per kelas (stratified split).
    """
    random.seed(seed)
    np.random.seed(seed)

    source = Path(source_dir)
    if not source.exists():
        print(f"[ERROR] Folder tidak ditemukan: {source}")
        print("  Jalankan dulu: python dataset_manager.py --action download")
        return

    class_dirs = sorted([d for d in source.iterdir() if d.is_dir()])
    if not class_dirs:
        print(f"[ERROR] Tidak ada folder kelas di {source}")
        return

    print(f"\n[SPLIT] Memisahkan dataset (stratified)...")
    print(f"  Rasio  : train={train:.0%}  val={val:.0%}  test={test:.0%}")
    print(f"  Seed   : {seed}\n")

    for split in ("train", "val", "test"):
        (DATASET_ROOT / split).mkdir(parents=True, exist_ok=True)

    stats = Counter()

    for class_dir in class_dirs:
        images = sorted(
            list(class_dir.glob("*.png")) +
            list(class_dir.glob("*.jpg"))
        )
        if not images:
            continue

        random.shuffle(images)
        n = len(images)
        n_train = int(n * train)
        n_val   = int(n * val)

        buckets = {
            "train": images[:n_train],
            "val":   images[n_train : n_train + n_val],
            "test":  images[n_train + n_val:],
        }

        for split_name, files in buckets.items():
            dest = DATASET_ROOT / split_name / class_dir.name
            dest.mkdir(parents=True, exist_ok=True)

            for src in files:
                import shutil
                shutil.copy2(src, dest / src.name)
                stats[split_name] += 1

            # Copy class_info.json
            info = class_dir / "class_info.json"
            if info.exists():
                import shutil
                shutil.copy2(info, dest / "class_info.json")

    # Simpan ringkasan split
    summary = {
        "train": stats["train"],
        "val":   stats["val"],
        "test":  stats["test"],
        "total": sum(stats.values()),
        "classes": len(class_dirs),
        "ratios": {"train": train, "val": val, "test": test},
        "seed": seed,
    }
    with open(DATASET_ROOT / "split_info.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"  Kelas  : {summary['classes']}")
    print(f"  Train  : {stats['train']} gambar")
    print(f"  Val    : {stats['val']} gambar")
    print(f"  Test   : {stats['test']} gambar")
    print(f"  Total  : {summary['total']} gambar")
    print(f"\n[OK] Split selesai → dataset/train|val|test")


# ─── Info Statistik ───────────────────────────────────────────────
def show_info():
    print("\n" + "="*50)
    print("  STATISTIK DATASET")
    print("="*50)

    info_file = DATASET_ROOT / "split_info.json"
    if info_file.exists():
        with open(info_file) as f:
            info = json.load(f)
        print(f"  Sumber   : {DATASET_HF}")
        print(f"  Kelas    : {info['classes']}")
        print(f"  Train    : {info['train']} gambar")
        print(f"  Val      : {info['val']} gambar")
        print(f"  Test     : {info['test']} gambar")
        print(f"  Total    : {info['total']} gambar")

    lbl_file = DATASET_ROOT / "label_mapping.json"
    if lbl_file.exists():
        with open(lbl_file, encoding="utf-8") as f:
            mapping = json.load(f)
        print(f"\n  Contoh kelas:")
        for i, (k, v) in enumerate(mapping.items()):
            print(f"    [{k:>3}] {v}")
            if i >= 9:
                print(f"    ... ({len(mapping)} total)")
                break

    for split in ("train", "val", "test"):
        split_dir = DATASET_ROOT / split
        if not split_dir.exists():
            continue
        classes = [d for d in split_dir.iterdir() if d.is_dir()]
        imgs = sum(len(list(c.glob("*.png"))) for c in classes)
        print(f"\n  {split.upper():6s}: {len(classes)} kelas, {imgs} gambar")

    print("="*50)


# ─── CLI ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--action",
                        choices=["download", "split", "info", "all"],
                        default="info")
    parser.add_argument("--train", type=float, default=0.70)
    parser.add_argument("--val",   type=float, default=0.15)
    parser.add_argument("--test",  type=float, default=0.15)
    parser.add_argument("--seed",  type=int,   default=42)
    args = parser.parse_args()

    if abs(args.train + args.val + args.test - 1.0) > 0.001:
        print("[ERROR] --train + --val + --test harus = 1.0")
        sys.exit(1)

    if args.action in ("download", "all"):
        download_dataset()

    if args.action in ("split", "all"):
        split_dataset(train=args.train, val=args.val,
                      test=args.test, seed=args.seed)

    if args.action in ("info", "all"):
        show_info()
