"""
Training Script — Japanese Character CNN
==========================================
Melatih model CNN untuk mengenali karakter Jepang.

Penggunaan:
  python train.py
  python train.py --epochs 30 --batch 64
"""

import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path

# ─── Cek TensorFlow ───────────────────────────────────────────────
try:
    import tensorflow as tf
    from tensorflow import keras
    print(f"[OK] TensorFlow {tf.__version__}")
except ImportError:
    print("[ERROR] TensorFlow tidak ditemukan.")
    print("  Install: pip install tensorflow")
    sys.exit(1)

try:
    import cv2
except ImportError:
    print("[ERROR] OpenCV tidak ditemukan.")
    print("  Install: pip install opencv-python")
    sys.exit(1)

IMG_SIZE = 64
DATASET_ROOT = Path("dataset")


# ─── Data Loader ──────────────────────────────────────────────────
def load_split(split_name, verbose=True):
    """Load gambar dari satu split (train/val/test)"""
    split_dir = DATASET_ROOT / split_name
    if not split_dir.exists():
        print(f"[ERROR] Folder {split_dir} tidak ditemukan.")
        print("  Jalankan dulu: python dataset_manager.py --action all")
        return None, None

    class_dirs = sorted([d for d in split_dir.iterdir() if d.is_dir()])
    if not class_dirs:
        print(f"[ERROR] Tidak ada folder kelas di {split_dir}")
        return None, None

    X, y = [], []
    for class_dir in class_dirs:
        # Ambil indeks kelas dari nama folder (class_XXX)
        folder_name = class_dir.name
        try:
            class_idx = int(folder_name.split("_")[1])
        except (IndexError, ValueError):
            continue

        images = list(class_dir.glob("*.png")) + list(class_dir.glob("*.jpg"))
        for img_path in images:
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            # Pastikan hitam=karakter, putih=background (binarisasi)
            _, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV)
            X.append(img)
            y.append(class_idx)

    X = np.array(X, dtype=np.float32) / 255.0
    X = X.reshape(-1, IMG_SIZE, IMG_SIZE, 1)
    y = np.array(y, dtype=np.int32)

    if verbose:
        print(f"  {split_name:6s}: {len(X):5d} gambar, {len(np.unique(y))} kelas")

    return X, y


# ─── Bangun Model ─────────────────────────────────────────────────
def build_model(num_classes):
    model = keras.Sequential([
        keras.layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),

        # Block 1
        keras.layers.Conv2D(32, 3, activation='relu', padding='same'),
        keras.layers.BatchNormalization(),
        keras.layers.Conv2D(32, 3, activation='relu', padding='same'),
        keras.layers.MaxPooling2D(2),
        keras.layers.Dropout(0.25),

        # Block 2
        keras.layers.Conv2D(64, 3, activation='relu', padding='same'),
        keras.layers.BatchNormalization(),
        keras.layers.Conv2D(64, 3, activation='relu', padding='same'),
        keras.layers.MaxPooling2D(2),
        keras.layers.Dropout(0.25),

        # Block 3
        keras.layers.Conv2D(128, 3, activation='relu', padding='same'),
        keras.layers.BatchNormalization(),
        keras.layers.MaxPooling2D(2),
        keras.layers.Dropout(0.25),

        # Classifier head
        keras.layers.Flatten(),
        keras.layers.Dense(512, activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(num_classes, activation='softmax'),
    ], name="JapaneseCharCNN")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


# ─── Augmentasi ───────────────────────────────────────────────────
def get_augmentation_layer():
    """Data augmentation untuk training"""
    return keras.Sequential([
        keras.layers.RandomRotation(0.05),
        keras.layers.RandomZoom(0.1),
        keras.layers.RandomTranslation(0.05, 0.05),
    ], name="augmentation")


# ─── Training Utama ───────────────────────────────────────────────
def train(epochs=20, batch_size=32, model_save_path="models/japanese_char_model.h5"):
    print("\n" + "="*55)
    print("  TRAINING — Japanese Character Recognition CNN")
    print("="*55)

    # Load data
    print("\n[1/4] Memuat dataset...")
    X_train, y_train = load_split("train")
    X_val,   y_val   = load_split("val")
    X_test,  y_test  = load_split("test")

    if X_train is None:
        sys.exit(1)

    num_classes = int(max(
        y_train.max(), y_val.max(), y_test.max()
    ) + 1)
    print(f"\n  Jumlah kelas: {num_classes}")
    print(f"  Ukuran input: {IMG_SIZE}x{IMG_SIZE}x1")

    # Bangun model
    print("\n[2/4] Membangun model...")
    model = build_model(num_classes)
    model.summary(line_length=60)

    # Callbacks
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            model_save_path,
            save_best_only=True,
            monitor='val_accuracy',
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=5,
            min_lr=1e-6, verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy', patience=10,
            restore_best_weights=True, verbose=1
        ),
        keras.callbacks.CSVLogger("models/training_log.csv"),
    ]

    # Training
    print(f"\n[3/4] Training ({epochs} epochs, batch={batch_size})...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )

    # Evaluasi pada test set
    print("\n[4/4] Evaluasi pada test set...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n  Test Loss     : {test_loss:.4f}")
    print(f"  Test Accuracy : {test_acc*100:.2f}%")

    # Simpan hasil
    results = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "epochs_trained": len(history.history["loss"]),
        "num_classes": num_classes,
        "model_path": model_save_path,
    }
    with open("models/eval_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[OK] Model disimpan: {model_save_path}")
    print(f"[OK] Log training  : models/training_log.csv")
    print(f"[OK] Hasil eval    : models/eval_results.json")
    print("="*55)

    return model, history


# ─── Entry Point ──────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch",  type=int, default=32)
    parser.add_argument("--model",  default="models/japanese_char_model.h5")
    args = parser.parse_args()

    train(epochs=args.epochs, batch_size=args.batch, model_save_path=args.model)
