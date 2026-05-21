"""
Training Script — Japanese Character CNN (HuggingFace Dataset)
===============================================================
Dua mode training:
  1. Dari disk (setelah dataset_manager.py --action all)
  2. Langsung dari HuggingFace (tanpa simpan ke disk)

Penggunaan:
  python train.py                        # Load dari disk
  python train.py --from_hf              # Langsung dari HuggingFace
  python train.py --epochs 30 --batch 64
"""

import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path

try:
    import tensorflow as tf
    from tensorflow import keras
    print(f"[OK] TensorFlow {tf.__version__}")
except ImportError:
    print("[ERROR] Install: pip install tensorflow")
    sys.exit(1)

try:
    import cv2
except ImportError:
    print("[ERROR] Install: pip install opencv-python")
    sys.exit(1)

IMG_SIZE     = 64
DATASET_ROOT = Path("dataset")
DATASET_HF   = "Silviase/JPCharRecog"


# ─── Load dari HuggingFace langsung ───────────────────────────────
def load_from_huggingface():
    """Download dan konversi langsung ke numpy array"""
    try:
        from datasets import load_dataset
    except ImportError:
        print("[ERROR] Install: pip install datasets")
        sys.exit(1)

    from PIL import Image as PILImage

    print(f"\n[HF] Memuat dataset dari HuggingFace: {DATASET_HF}")
    ds = load_dataset(DATASET_HF)

    # Gabung semua split
    all_imgs, all_labels = [], []
    for split_name, split_data in ds.items():
        print(f"  {split_name}: {len(split_data)} sampel")
        for item in split_data:
            img = item.get("image") or item.get("img")
            lbl = item.get("label") or item.get("labels")
            if img is None or lbl is None:
                continue
            if isinstance(img, PILImage.Image):
                img = np.array(img.convert("L").resize((IMG_SIZE, IMG_SIZE)))
            elif isinstance(img, np.ndarray):
                img = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                                 (IMG_SIZE, IMG_SIZE))
            all_imgs.append(img)
            all_labels.append(int(lbl))

    # Ambil label mapping
    label_names = None
    for split_data in ds.values():
        feat = split_data.features.get("label")
        if feat and hasattr(feat, "names"):
            label_names = feat.names
            break

    num_classes = len(set(all_labels))
    print(f"\n  Total: {len(all_imgs)} gambar, {num_classes} kelas")

    # Simpan label mapping
    if label_names:
        mapping = {i: name for i, name in enumerate(label_names)}
        DATASET_ROOT.mkdir(exist_ok=True)
        with open(DATASET_ROOT / "label_mapping.json", "w", encoding="utf-8") as f:
            json.dump(mapping, f, ensure_ascii=False, indent=2)
        print(f"  Label mapping disimpan ke dataset/label_mapping.json")

    # Stratified split 70/15/15
    from collections import defaultdict
    import random
    random.seed(42)
    np.random.seed(42)

    class_buckets = defaultdict(list)
    for img, lbl in zip(all_imgs, all_labels):
        class_buckets[lbl].append(img)

    X_tr, y_tr = [], []
    X_va, y_va = [], []
    X_te, y_te = [], []

    for lbl, imgs in class_buckets.items():
        random.shuffle(imgs)
        n = len(imgs)
        n_tr = int(n * 0.70)
        n_va = int(n * 0.15)
        X_tr += imgs[:n_tr];            y_tr += [lbl] * n_tr
        X_va += imgs[n_tr:n_tr+n_va];  y_va += [lbl] * (len(imgs[n_tr:n_tr+n_va]))
        X_te += imgs[n_tr+n_va:];      y_te += [lbl] * (len(imgs[n_tr+n_va:]))

    def to_tensor(X, y):
        arr = np.array(X, dtype=np.float32) / 255.0
        arr = arr.reshape(-1, IMG_SIZE, IMG_SIZE, 1)
        return arr, np.array(y, dtype=np.int32)

    return to_tensor(X_tr, y_tr), to_tensor(X_va, y_va), to_tensor(X_te, y_te), num_classes


# ─── Load dari disk ───────────────────────────────────────────────
def load_from_disk(split_name):
    """Load gambar dari dataset/train|val|test"""
    split_dir = DATASET_ROOT / split_name
    if not split_dir.exists():
        print(f"[ERROR] Folder tidak ditemukan: {split_dir}")
        print("  Jalankan: python dataset_manager.py --action all")
        return None, None

    class_dirs = sorted([d for d in split_dir.iterdir() if d.is_dir()])
    X, y = [], []

    for class_dir in class_dirs:
        try:
            class_idx = int(class_dir.name.split("_")[1])
        except (IndexError, ValueError):
            continue

        for img_path in list(class_dir.glob("*.png")) + list(class_dir.glob("*.jpg")):
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            _, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV)
            X.append(img)
            y.append(class_idx)

    X = np.array(X, dtype=np.float32) / 255.0
    X = X.reshape(-1, IMG_SIZE, IMG_SIZE, 1)
    y = np.array(y, dtype=np.int32)
    print(f"  {split_name:6s}: {len(X):5d} gambar, {len(np.unique(y))} kelas")
    return X, y


# ─── Model CNN ────────────────────────────────────────────────────
def build_model(num_classes):
    model = keras.Sequential([
        keras.layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),

        keras.layers.Conv2D(32, 3, activation='relu', padding='same'),
        keras.layers.BatchNormalization(),
        keras.layers.Conv2D(32, 3, activation='relu', padding='same'),
        keras.layers.MaxPooling2D(2),
        keras.layers.Dropout(0.25),

        keras.layers.Conv2D(64, 3, activation='relu', padding='same'),
        keras.layers.BatchNormalization(),
        keras.layers.Conv2D(64, 3, activation='relu', padding='same'),
        keras.layers.MaxPooling2D(2),
        keras.layers.Dropout(0.25),

        keras.layers.Conv2D(128, 3, activation='relu', padding='same'),
        keras.layers.BatchNormalization(),
        keras.layers.MaxPooling2D(2),
        keras.layers.Dropout(0.25),

        keras.layers.Flatten(),
        keras.layers.Dense(512, activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(num_classes, activation='softmax'),
    ], name="JapaneseCharCNN")

    model.compile(
        optimizer=keras.optimizers.Adam(0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


# ─── Training ─────────────────────────────────────────────────────
def train(epochs=20, batch_size=32, from_hf=False,
          model_path="models/japanese_char_model.h5"):

    print("\n" + "="*55)
    print("  TRAINING — Japanese Character CNN")
    print(f"  Sumber dataset: {'HuggingFace' if from_hf else 'Disk lokal'}")
    print("="*55)

    # ── Load data ──────────────────────────────────────
    print("\n[1/4] Memuat dataset...")
    if from_hf:
        (X_train, y_train), (X_val, y_val), (X_test, y_test), num_classes = \
            load_from_huggingface()
    else:
        X_train, y_train = load_from_disk("train")
        X_val,   y_val   = load_from_disk("val")
        X_test,  y_test  = load_from_disk("test")
        if X_train is None:
            sys.exit(1)
        num_classes = int(max(y_train.max(), y_val.max(), y_test.max()) + 1)

    print(f"\n  Kelas    : {num_classes}")
    print(f"  Train    : {len(X_train)}")
    print(f"  Val      : {len(X_val)}")
    print(f"  Test     : {len(X_test)}")

    # ── Bangun model ───────────────────────────────────
    print("\n[2/4] Membangun model...")
    model = build_model(num_classes)
    model.summary(line_length=60)

    # ── Callbacks ──────────────────────────────────────
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            model_path, save_best_only=True,
            monitor='val_accuracy', verbose=1),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=5,
            min_lr=1e-6, verbose=1),
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy', patience=10,
            restore_best_weights=True, verbose=1),
        keras.callbacks.CSVLogger("models/training_log.csv"),
    ]

    # ── Training ───────────────────────────────────────
    print(f"\n[3/4] Training ({epochs} epochs, batch={batch_size})...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )

    # ── Evaluasi ───────────────────────────────────────
    print("\n[4/4] Evaluasi pada test set...")
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n  Test Loss     : {loss:.4f}")
    print(f"  Test Accuracy : {acc*100:.2f}%")

    results = {
        "source": "huggingface" if from_hf else "disk",
        "dataset": DATASET_HF,
        "test_loss": float(loss),
        "test_accuracy": float(acc),
        "epochs_trained": len(history.history["loss"]),
        "num_classes": num_classes,
    }
    os.makedirs("models", exist_ok=True)
    with open("models/eval_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[OK] Model  : {model_path}")
    print(f"[OK] Log    : models/training_log.csv")
    print(f"[OK] Hasil  : models/eval_results.json")
    print("="*55)


# ─── Entry Point ──────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",   type=int,  default=20)
    parser.add_argument("--batch",    type=int,  default=32)
    parser.add_argument("--from_hf",  action="store_true",
                        help="Load langsung dari HuggingFace (tanpa simpan ke disk)")
    parser.add_argument("--model",    default="models/japanese_char_model.h5")
    args = parser.parse_args()

    train(epochs=args.epochs, batch_size=args.batch,
          from_hf=args.from_hf, model_path=args.model)
