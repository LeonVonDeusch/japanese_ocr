# 🇯🇵 Japanese Character Pattern Recognition

Sistem pengenalan karakter Jepang (Hiragana, Katakana, Kanji) secara realtime
menggunakan kamera laptop atau kamera HP.

---

## 📁 Struktur Proyek

```
japanese_ocr/
├── main.py              ← Aplikasi utama (kamera + realtime recognition)
├── dataset_manager.py   ← Buat & pisahkan dataset
├── train.py             ← Training model CNN
├── requirements.txt     ← Dependensi Python
├── dataset/
│   ├── raw/             ← Dataset mentah (sebelum split)
│   │   └── class_000/   ← Tiap folder = satu kelas karakter
│   ├── train/           ← 70% data untuk training
│   ├── val/             ← 15% data untuk validasi
│   └── test/            ← 15% data untuk evaluasi akhir
└── models/
    ├── japanese_char_model.h5  ← Model terlatih
    └── training_log.csv        ← Log akurasi per epoch
```

---

## ⚙️ Instalasi

```bash
# 1. Install dependensi
pip install -r requirements.txt

# 2. (Opsional) Unduh font Jepang untuk generate dataset
#    Letakkan di: fonts/NotoSansJP-Regular.ttf
#    Download: https://fonts.google.com/noto/specimen/Noto+Sans+JP
```

---

## 🚀 Cara Penggunaan

### Langkah 1 — Siapkan Dataset

```bash
# Buat dataset sintetik (50 sampel per kelas) + langsung split
python dataset_manager.py --action all

# Atau terpisah:
python dataset_manager.py --action generate --samples 100
python dataset_manager.py --action split --train 0.7 --val 0.15 --test 0.15

# Lihat statistik dataset
python dataset_manager.py --action info
```

### Langkah 2 — Training Model

```bash
python train.py
# Atau dengan parameter custom:
python train.py --epochs 30 --batch 64
```

### Langkah 3 — Jalankan Kamera

```bash
# Kamera laptop (indeks 0)
python main.py

# Kamera HP (via DroidCam atau IP Webcam, biasanya indeks 1)
python main.py --camera 1
```

---

## 📷 Menghubungkan Kamera HP

### Opsi A — DroidCam (Android/iOS)
1. Install aplikasi **DroidCam** di HP
2. Install **DroidCam Client** di PC: https://www.dev47apps.com/
3. Hubungkan via USB atau WiFi
4. Jalankan: `python main.py --camera 1`

### Opsi B — IP Webcam (Android)
1. Install **IP Webcam** dari Play Store
2. Tekan "Start Server" di HP
3. Catat URL (contoh: `http://192.168.1.5:8080`)
4. Edit `main.py`, ubah baris:
   ```python
   cap = cv2.VideoCapture("http://192.168.1.5:8080/video")
   ```

### Opsi C — EpocCam (iPhone)
1. Install **EpocCam** di iPhone dan PC
2. HP otomatis terdeteksi sebagai kamera virtual

---

## 🎮 Kontrol Aplikasi

| Tombol | Fungsi |
|--------|--------|
| `SPACE` | Freeze / Unfreeze frame untuk prediksi |
| `S` | Simpan ROI ke dataset |
| `+` / `-` | Perbesar / perkecil kotak ROI |
| `Q` / `ESC` | Keluar |

---

## 📊 Karakter yang Didukung

| Jenis | Jumlah | Contoh |
|-------|--------|--------|
| Hiragana | 46 | あいうえお... |
| Katakana | 46 | アイウエオ... |
| Kanji dasar | 34 | 一二三四五... |
| **Total** | **126** | |

---

## 🔧 Tips

- **Dataset sendiri**: Tulis karakter di kertas putih dengan spidol hitam,
  potret dengan kamera, lalu simpan menggunakan tombol `S`
- **Akurasi rendah**: Tambah sampel per kelas (`--samples 200`) dan epoch training
- **Kamera tidak terdeteksi**: Coba indeks 0, 1, 2 bergantian
