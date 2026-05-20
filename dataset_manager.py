"""
Dataset Manager — Japanese Character Recognition
==================================================
Membuat, memvalidasi, dan memisahkan dataset menjadi:
  dataset/train/   → 70%
  dataset/val/     → 15%
  dataset/test/    → 15%

Penggunaan:
  python dataset_manager.py --action generate   # Buat dataset sintetik
  python dataset_manager.py --action split      # Pisahkan dataset
  python dataset_manager.py --action info       # Lihat statistik
"""

import os
import sys
import shutil
import random
import json
import argparse
import numpy as np
from pathlib import Path

try:
    import cv2
    CV2_OK = True
except ImportError:
    CV2_OK = False
    print("[ERROR] OpenCV tidak ditemukan. Install: pip install opencv-python")

try:
    from PIL import Image, ImageDraw, ImageFont
    PIL_OK = True
except ImportError:
    PIL_OK = False
    print("[WARN] Pillow tidak ditemukan. Install: pip install Pillow")


# ─── Karakter Jepang ──────────────────────────────────────────────
HIRAGANA = list("あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん")
KATAKANA = list("アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワヲン")
KANJI_BASIC = list("一二三四五六七八九十百千万円年月日時分秒人口大小中上下左右前後東西南北")

ALL_CHARS = HIRAGANA + KATAKANA + KANJI_BASIC
CLASS_MAP = {i: ch for i, ch in enumerate(ALL_CHARS)}
CHAR_MAP  = {ch: i for i, ch in enumerate(ALL_CHARS)}

IMG_SIZE = 64
DATASET_ROOT = Path("dataset")
SPLITS = {
    "train": 0.70,
    "val":   0.15,
    "test":  0.15,
}


# ─── Generator Dataset Sintetik ───────────────────────────────────
class SyntheticDatasetGenerator:
    """
    Membuat dataset gambar karakter Jepang secara sintetik
    menggunakan font sistem (membutuhkan Pillow).
    """

    # Font Jepang yang umumnya ada di sistem
    FONT_CANDIDATES = [
        "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
        "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",          # macOS
        "C:/Windows/Fonts/msgothic.ttc",                            # Windows
        "C:/Windows/Fonts/msmincho.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJKjp-Regular.otf",
    ]

    def __init__(self, output_dir="dataset/raw", samples_per_class=50):
        self.output_dir = Path(output_dir)
        self.samples_per_class = samples_per_class
        self.font_path = self._find_font()

    def _find_font(self):
        for fp in self.FONT_CANDIDATES:
            if os.path.exists(fp):
                print(f"[OK] Font ditemukan: {fp}")
                return fp
        print("[WARN] Font Jepang tidak ditemukan di sistem.")
        print("  → Unduh NotoSansCJK: https://fonts.google.com/noto/specimen/Noto+Sans+JP")
        print("  → Simpan di: ./fonts/NotoSansJP-Regular.ttf")
        if os.path.exists("./fonts/NotoSansJP-Regular.ttf"):
            return "./fonts/NotoSansJP-Regular.ttf"
        return None

    def _render_char(self, char, font_size=48, augment=True):
        """Render satu karakter ke gambar PIL dengan augmentasi"""
        if not PIL_OK:
            return None

        img = Image.new("L", (IMG_SIZE, IMG_SIZE), color=255)
        draw = ImageDraw.Draw(img)

        if self.font_path:
            try:
                font = ImageFont.truetype(self.font_path, font_size)
            except Exception:
                font = ImageFont.load_default()
        else:
            font = ImageFont.load_default()

        # Posisi tengah
        bbox = draw.textbbox((0, 0), char, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        x = (IMG_SIZE - tw) // 2 - bbox[0]
        y = (IMG_SIZE - th) // 2 - bbox[1]

        if augment:
            # Slight random offset
            x += random.randint(-4, 4)
            y += random.randint(-4, 4)

        draw.text((x, y), char, fill=0, font=font)

        if augment:
            img = self._augment(img)

        return img

    def _augment(self, pil_img):
        """Augmentasi sederhana: rotasi, noise, blur"""
        import random
        # Random rotation ±10°
        angle = random.uniform(-10, 10)
        pil_img = pil_img.rotate(angle, fillcolor=255)

        # Convert ke array numpy untuk noise
        arr = np.array(pil_img).astype(np.float32)
        noise = np.random.normal(0, 8, arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)

        if CV2_OK and random.random() > 0.5:
            arr = cv2.GaussianBlur(arr, (3, 3), 0)

        return Image.fromarray(arr)

    def generate(self):
        """Generate dataset untuk semua kelas"""
        if not PIL_OK:
            print("[ERROR] Pillow diperlukan untuk generate dataset sintetik.")
            print("  Install: pip install Pillow")
            return

        print(f"\n[GEN] Membuat dataset sintetik...")
        print(f"  Kelas    : {len(ALL_CHARS)}")
        print(f"  Sampel   : {self.samples_per_class} per kelas")
        print(f"  Total    : {len(ALL_CHARS) * self.samples_per_class} gambar")
        print(f"  Output   : {self.output_dir}\n")

        total = 0
        for idx, char in enumerate(ALL_CHARS):
            # Nama folder aman (tanpa karakter unicode di nama)
            class_dir = self.output_dir / f"class_{idx:03d}"
            class_dir.mkdir(parents=True, exist_ok=True)

            # Simpan metadata kelas
            meta = {"index": idx, "char": char, "unicode": hex(ord(char))}
            with open(class_dir / "class_info.json", "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)

            for s in range(self.samples_per_class):
                # Variasikan ukuran font sedikit
                fsize = random.randint(36, 52)
                img = self._render_char(char, font_size=fsize, augment=(s > 0))
                if img is None:
                    continue
                img.save(class_dir / f"sample_{s:04d}.png")
                total += 1

            if (idx + 1) % 10 == 0:
                print(f"  [{idx+1:3d}/{len(ALL_CHARS)}] {char}  → {total} gambar dibuat")

        print(f"\n[OK] Dataset sintetik selesai: {total} gambar di {self.output_dir}")


# ─── Dataset Splitter ─────────────────────────────────────────────
class DatasetSplitter:
    """
    Memisahkan dataset menjadi train / val / test
    dengan distribusi yang seimbang per kelas.
    """

    def __init__(self, source_dir="dataset/raw", dest_root="dataset",
                 train=0.70, val=0.15, test=0.15, seed=42):
        self.source_dir = Path(source_dir)
        self.dest_root  = Path(dest_root)
        self.ratios = {"train": train, "val": val, "test": test}
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)

    def split(self):
        """Jalankan pemisahan dataset"""
        if not self.source_dir.exists():
            print(f"[ERROR] Direktori sumber tidak ditemukan: {self.source_dir}")
            print("  Jalankan dulu: python dataset_manager.py --action generate")
            return

        # Buat direktori tujuan
        for split in self.ratios:
            (self.dest_root / split).mkdir(parents=True, exist_ok=True)

        class_dirs = sorted([d for d in self.source_dir.iterdir() if d.is_dir()])
        if not class_dirs:
            print(f"[ERROR] Tidak ada folder kelas di {self.source_dir}")
            return

        print(f"\n[SPLIT] Memisahkan dataset...")
        print(f"  Sumber  : {self.source_dir}")
        print(f"  Rasio   : train={self.ratios['train']:.0%}  "
              f"val={self.ratios['val']:.0%}  test={self.ratios['test']:.0%}\n")

        stats = {"train": 0, "val": 0, "test": 0, "classes": 0}

        for class_dir in class_dirs:
            images = list(class_dir.glob("*.png")) + \
                     list(class_dir.glob("*.jpg")) + \
                     list(class_dir.glob("*.jpeg"))

            if not images:
                continue

            random.shuffle(images)
            n = len(images)
            n_train = int(n * self.ratios["train"])
            n_val   = int(n * self.ratios["val"])

            split_indices = {
                "train": images[:n_train],
                "val":   images[n_train:n_train + n_val],
                "test":  images[n_train + n_val:],
            }

            for split_name, files in split_indices.items():
                dest_class = self.dest_root / split_name / class_dir.name
                dest_class.mkdir(parents=True, exist_ok=True)

                for src_file in files:
                    shutil.copy2(src_file, dest_class / src_file.name)
                    stats[split_name] += 1

                # Copy info kelas
                info_file = class_dir / "class_info.json"
                if info_file.exists():
                    shutil.copy2(info_file, dest_class / "class_info.json")

            stats["classes"] += 1

        # Simpan info split
        split_info = {
            "total_classes": stats["classes"],
            "train_images":  stats["train"],
            "val_images":    stats["val"],
            "test_images":   stats["test"],
            "ratios": self.ratios,
            "seed": self.seed,
        }
        with open(self.dest_root / "split_info.json", "w") as f:
            json.dump(split_info, f, indent=2)

        print(f"  Kelas   : {stats['classes']}")
        print(f"  Train   : {stats['train']} gambar")
        print(f"  Val     : {stats['val']} gambar")
        print(f"  Test    : {stats['test']} gambar")
        print(f"\n[OK] Split selesai → {self.dest_root}/")


# ─── Info & Statistik ─────────────────────────────────────────────
def show_dataset_info(dataset_root="dataset"):
    """Tampilkan statistik dataset"""
    root = Path(dataset_root)
    info_file = root / "split_info.json"

    print("\n" + "="*50)
    print("  STATISTIK DATASET")
    print("="*50)

    if info_file.exists():
        with open(info_file) as f:
            info = json.load(f)
        print(f"  Kelas     : {info['total_classes']}")
        print(f"  Train     : {info['train_images']} gambar")
        print(f"  Val       : {info['val_images']} gambar")
        print(f"  Test      : {info['test_images']} gambar")
        total = info['train_images'] + info['val_images'] + info['test_images']
        print(f"  Total     : {total} gambar")
        print(f"  Rasio     : {info['ratios']}")

    # Hitung per-split
    for split in ["train", "val", "test"]:
        split_dir = root / split
        if not split_dir.exists():
            continue
        classes = [d for d in split_dir.iterdir() if d.is_dir()]
        total_imgs = sum(
            len(list(c.glob("*.png")) + list(c.glob("*.jpg")))
            for c in classes
        )
        print(f"\n  {split.upper():6s}: {len(classes)} kelas, {total_imgs} gambar")

        if classes:
            counts = []
            for c in classes:
                n = len(list(c.glob("*.png")) + list(c.glob("*.jpg")))
                counts.append(n)
            if counts:
                print(f"    Min/Max/Avg per kelas: "
                      f"{min(counts)} / {max(counts)} / {np.mean(counts):.1f}")

    print("="*50)


# ─── CLI ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dataset Manager untuk Japanese Character OCR")
    parser.add_argument("--action", choices=["generate", "split", "info", "all"],
                        default="info",
                        help="generate=buat dataset sintetik | split=pisahkan | info=statistik | all=keduanya")
    parser.add_argument("--samples", type=int, default=50,
                        help="Jumlah sampel per kelas saat generate (default: 50)")
    parser.add_argument("--source", default="dataset/raw",
                        help="Folder sumber gambar untuk split (default: dataset/raw)")
    parser.add_argument("--train", type=float, default=0.70)
    parser.add_argument("--val",   type=float, default=0.15)
    parser.add_argument("--test",  type=float, default=0.15)
    args = parser.parse_args()

    if abs(args.train + args.val + args.test - 1.0) > 0.001:
        print("[ERROR] train + val + test harus = 1.0")
        sys.exit(1)

    if args.action in ("generate", "all"):
        gen = SyntheticDatasetGenerator(samples_per_class=args.samples)
        gen.generate()

    if args.action in ("split", "all"):
        splitter = DatasetSplitter(
            source_dir=args.source,
            train=args.train, val=args.val, test=args.test
        )
        splitter.split()

    if args.action in ("info", "all"):
        show_dataset_info()

    if args.action == "info":
        # Coba tampilkan walau belum ada split
        raw_dir = Path("dataset/raw")
        if raw_dir.exists():
            classes = [d for d in raw_dir.iterdir() if d.is_dir()]
            if classes:
                print(f"\n  RAW: {len(classes)} kelas di {raw_dir}")
        else:
            print("\n  Belum ada dataset. Jalankan: python dataset_manager.py --action generate")
