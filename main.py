"""
Japanese Character Pattern Recognition
========================================
Mengenali karakter Hiragana, Katakana, dan Kanji dari kamera laptop/HP
Gunakan: python main.py
"""

import cv2
import numpy as np
import os
import sys
import time
import json
from datetime import datetime

# ─── Cek dependensi ───────────────────────────────────────────────
try:
    import tensorflow as tf
    from tensorflow import keras
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("[INFO] TensorFlow tidak ditemukan. Mode DEMO aktif (tanpa prediksi model).")

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# ─── Karakter Jepang ──────────────────────────────────────────────
HIRAGANA = list("あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん")
KATAKANA = list("アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワヲン")
KANJI_BASIC = list("一二三四五六七八九十百千万円年月日時分秒人口大小中上下左右前後東西南北")

ALL_CLASSES = HIRAGANA + KATAKANA + KANJI_BASIC
CLASS_NAMES = {i: char for i, char in enumerate(ALL_CLASSES)}
TOTAL_CLASSES = len(ALL_CLASSES)

print(f"[INFO] Total kelas karakter: {TOTAL_CLASSES}")
print(f"  - Hiragana : {len(HIRAGANA)} karakter")
print(f"  - Katakana : {len(KATAKANA)} karakter")
print(f"  - Kanji    : {len(KANJI_BASIC)} karakter")


# ─── Preprocessing ────────────────────────────────────────────────
class ImagePreprocessor:
    """Preprocessing gambar untuk karakter Jepang"""

    IMG_SIZE = 64

    @staticmethod
    def preprocess_frame(frame):
        """Konversi frame kamera → tensor siap prediksi"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Adaptif threshold untuk berbagai kondisi cahaya
        thresh = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2
        )
        resized = cv2.resize(thresh, (ImagePreprocessor.IMG_SIZE, ImagePreprocessor.IMG_SIZE))
        normalized = resized.astype(np.float32) / 255.0
        return normalized.reshape(1, ImagePreprocessor.IMG_SIZE, ImagePreprocessor.IMG_SIZE, 1)

    @staticmethod
    def preprocess_roi(roi):
        """Proses Region of Interest (kotak seleksi)"""
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # Denoise
        denoised = cv2.fastNlMeansDenoising(gray, h=10)
        # Binarisasi
        _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # Padding agar karakter tidak terpotong
        padded = cv2.copyMakeBorder(thresh, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=0)
        resized = cv2.resize(padded, (ImagePreprocessor.IMG_SIZE, ImagePreprocessor.IMG_SIZE))
        normalized = resized.astype(np.float32) / 255.0
        return normalized.reshape(1, ImagePreprocessor.IMG_SIZE, ImagePreprocessor.IMG_SIZE, 1)

    @staticmethod
    def draw_roi_overlay(frame, roi_box, prediction=None, confidence=0.0):
        """Gambar overlay UI di frame"""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = roi_box

        # Kotak ROI
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 100), 2)

        # Background label
        if prediction:
            label = f"{prediction}  ({confidence*100:.1f}%)"
            color = (0, 255, 100) if confidence > 0.7 else (0, 200, 255)
            cv2.rectangle(frame, (x1, y1 - 40), (x1 + 280, y1), (20, 20, 20), -1)
            cv2.putText(frame, label, (x1 + 5, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        # Sudut kotak (dekorasi)
        corner_len = 20
        thick = 3
        clr = (100, 255, 200)
        for cx, cy, dx, dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
            cv2.line(frame, (cx, cy), (cx + dx*corner_len, cy), clr, thick)
            cv2.line(frame, (cx, cy), (cx, cy + dy*corner_len), clr, thick)

        return frame


# ─── Model CNN Sederhana ──────────────────────────────────────────
def build_model(num_classes):
    """Bangun model CNN untuk klasifikasi karakter Jepang"""
    if not TF_AVAILABLE:
        return None

    model = keras.Sequential([
        keras.layers.Input(shape=(64, 64, 1)),

        # Block 1
        keras.layers.Conv2D(32, (3,3), activation='relu', padding='same'),
        keras.layers.BatchNormalization(),
        keras.layers.Conv2D(32, (3,3), activation='relu', padding='same'),
        keras.layers.MaxPooling2D(2, 2),
        keras.layers.Dropout(0.25),

        # Block 2
        keras.layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        keras.layers.BatchNormalization(),
        keras.layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        keras.layers.MaxPooling2D(2, 2),
        keras.layers.Dropout(0.25),

        # Block 3
        keras.layers.Conv2D(128, (3,3), activation='relu', padding='same'),
        keras.layers.BatchNormalization(),
        keras.layers.MaxPooling2D(2, 2),
        keras.layers.Dropout(0.25),

        # Classifier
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


# ─── Aplikasi Utama ───────────────────────────────────────────────
class JapaneseRecognitionApp:
    """Aplikasi realtime recognition karakter Jepang dari kamera"""

    def __init__(self, camera_index=0, model_path="models/japanese_char_model.h5"):
        self.camera_index = camera_index
        self.model_path = model_path
        self.model = None
        self.preprocessor = ImagePreprocessor()
        self.capture_mode = False
        self.last_prediction = None
        self.last_confidence = 0.0
        self.fps_counter = []
        self.saved_count = 0

        # ROI box di tengah frame
        self.roi_size = 200
        self._load_model()

    def _load_model(self):
        """Load model jika ada, atau buat baru"""
        if not TF_AVAILABLE:
            return
        if os.path.exists(self.model_path):
            print(f"[INFO] Memuat model dari: {self.model_path}")
            self.model = keras.models.load_model(self.model_path)
            print("[OK] Model berhasil dimuat!")
        else:
            print("[INFO] Model belum ada. Jalankan train.py untuk melatih model.")
            print("[INFO] Mode DEMO: kamera aktif tanpa prediksi.")

    def _get_roi_box(self, frame_h, frame_w):
        cx, cy = frame_w // 2, frame_h // 2
        half = self.roi_size // 2
        return (cx - half, cy - half, cx + half, cy + half)

    def _predict(self, roi_img):
        """Jalankan prediksi pada ROI"""
        if self.model is None or not TF_AVAILABLE:
            # Demo: tunjukkan karakter random
            idx = int(time.time() * 0.5) % TOTAL_CLASSES
            return CLASS_NAMES[idx], 0.42
        tensor = self.preprocessor.preprocess_roi(roi_img)
        preds = self.model.predict(tensor, verbose=0)[0]
        idx = np.argmax(preds)
        confidence = float(preds[idx])
        return CLASS_NAMES.get(idx, "?"), confidence

    def _draw_hud(self, frame, fps):
        """Tampilkan HUD info"""
        h, w = frame.shape[:2]
        # Panel atas
        cv2.rectangle(frame, (0, 0), (w, 50), (15, 15, 15), -1)
        cv2.putText(frame, "Japanese Character Recognition",
                    (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
        cv2.putText(frame, f"FPS: {fps:.1f}",
                    (w - 120, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 255, 200), 2)

        # Panel bawah — kontrol
        cv2.rectangle(frame, (0, h - 60), (w, h), (15, 15, 15), -1)
        controls = "[SPACE] Capture  [S] Simpan Dataset  [+/-] Ubah ROI  [Q] Keluar"
        cv2.putText(frame, controls, (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1)

        # Status simpan
        if self.saved_count > 0:
            txt = f"Tersimpan: {self.saved_count} gambar"
            cv2.putText(frame, txt, (10, h - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 255, 100), 1)
        return frame

    def save_sample(self, roi_img, label_idx):
        """Simpan sample ke folder dataset/train"""
        char = CLASS_NAMES.get(label_idx, "unknown")
        # Buat folder per kelas
        save_dir = os.path.join("dataset", "train", f"class_{label_idx:03d}_{char}")
        os.makedirs(save_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = os.path.join(save_dir, f"sample_{ts}.png")
        cv2.imwrite(filename, roi_img)
        self.saved_count += 1
        print(f"[SAVED] {filename}")

    def run(self):
        """Loop utama aplikasi"""
        print("\n" + "="*50)
        print("  JAPANESE CHARACTER RECOGNITION")
        print("="*50)
        print(f"  Kamera indeks : {self.camera_index}")
        print(f"  Model         : {'Dimuat' if self.model else 'DEMO mode'}")
        print("  Kontrol:")
        print("    SPACE  → Freeze/unfreeze untuk prediksi")
        print("    S      → Simpan ROI ke dataset")
        print("    +/-    → Besar/kecil ROI")
        print("    Q/ESC  → Keluar")
        print("="*50 + "\n")

        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            print(f"[ERROR] Tidak dapat membuka kamera indeks {self.camera_index}")
            print("  Coba: python main.py --camera 1  (untuk kamera kedua/HP)")
            sys.exit(1)

        # Kualitas kamera
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        frozen_frame = None
        freeze_active = False
        prev_time = time.time()

        while True:
            if not freeze_active:
                ret, frame = cap.read()
                if not ret:
                    print("[ERROR] Gagal membaca frame kamera.")
                    break
                # frame = cv2.flip(frame, 1)  # Mirror
            else:
                frame = frozen_frame.copy()

            h, w = frame.shape[:2]
            x1, y1, x2, y2 = self._get_roi_box(h, w)
            roi = frame[y1:y2, x1:x2]

            # Prediksi
            if roi.size > 0:
                pred, conf = self._predict(roi)
                self.last_prediction = pred
                self.last_confidence = conf

            # Gambar overlay
            frame = self.preprocessor.draw_roi_overlay(
                frame, (x1, y1, x2, y2),
                self.last_prediction, self.last_confidence
            )

            # FPS
            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time + 1e-9)
            prev_time = curr_time

            frame = self._draw_hud(frame, fps)

            # Preview ROI (pojok kanan atas)
            if roi.size > 0:
                roi_preview = cv2.resize(roi, (100, 100))
                frame[55:155, w-110:w-10] = roi_preview
                cv2.rectangle(frame, (w-112, 53), (w-8, 157), (100, 255, 200), 1)

            cv2.imshow("Japanese Character Recognition", frame)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), 27):  # Q atau ESC
                break
            elif key == ord(' '):
                freeze_active = not freeze_active
                if freeze_active:
                    frozen_frame = frame.copy()
                    print(f"[FREEZE] Prediksi: {self.last_prediction}  ({self.last_confidence*100:.1f}%)")
            elif key == ord('s') and roi.size > 0:
                # Simpan ke dataset — tanya label dulu via input
                print(f"\nMenyimpan ROI. Prediksi saat ini: {self.last_prediction}")
                label_in = input("  Masukkan indeks kelas (Enter = gunakan prediksi): ").strip()
                if label_in.isdigit():
                    self.save_sample(roi, int(label_in))
                else:
                    idx = [v for v, c in CLASS_NAMES.items() if c == self.last_prediction]
                    if idx:
                        self.save_sample(roi, idx[0])
            elif key == ord('+') or key == ord('='):
                self.roi_size = min(400, self.roi_size + 20)
            elif key == ord('-'):
                self.roi_size = max(80, self.roi_size - 20)

        cap.release()
        cv2.destroyAllWindows()
        print(f"\n[INFO] Selesai. Total gambar tersimpan: {self.saved_count}")


# ─── Entry Point ──────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Japanese Character Recognition via Camera")
    parser.add_argument("--camera", type=int, default=0,
                        help="Indeks kamera (0=laptop, 1=kamera kedua/HP via DroidCam)")
    args = parser.parse_args()

    app = JapaneseRecognitionApp(camera_index=args.camera)
    app.run()
