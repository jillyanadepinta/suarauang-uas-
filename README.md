# SuaraUang — Deteksi Nominal Uang Rupiah Berbasis YOLO11n untuk Membantu Tunanetra

Aplikasi web berbasis Flask dan **YOLO11n (Ultralytics)** yang mendeteksi nominal uang kertas Rupiah secara *real-time* melalui kamera dan langsung membacakan nominal serta total uang dalam Bahasa Indonesia menggunakan Web Speech API.

## Anggota Kelompok
- Mahasiswa 1: Deswita Nur Syafitri (`243107030027`)
- Mahasiswa 2: Jillyan Ade Pinta (`243107030013`)
- Mata Kuliah: Kecerdasan Buatan (D3 Manajemen Informatika, PSDKU Polinema Kota Kediri)

## Fitur Utama & Inovasi
- **Aksesibilitas Tunanetra:** layar pembuka penuh (*tap anywhere*), langsung aktif memindai tanpa perlu menekan tombol pemicu berulang kali.
- **Umpan Balik Suara Otomatis:** begitu deteksi yakin (`confidence >= 0.75`), sistem langsung membunyikan nada konfirmasi dan membacakan nominal + jumlah lembar (mendukung lebih dari 1 lembar sekaligus).
- **Visual Real-Time:** menampilkan kotak deteksi (*bounding box*) berwarna oranye (`conf >= 0.25`) sebagai indikasi mencari fokus dan hijau (`conf >= 0.75`) saat yakin, beserta total nominal dan riwayat bacaan terakhir.

## Dataset
- **Nama & Sumber:** Dataset **"Uang Rupiah"** oleh Ramzi — Roboflow Universe (Lisensi **CC BY 4.0**)
- **Tautan Dataset:** `https://universe.roboflow.com/ramzi-guyzk/uang-rupiah-li6sa`
- **Kelas (7 nominal):** `1k`, `2k`, `5k`, `10k`, `20k`, `50k`, `100k`.
- **Jumlah Anotasi Training:** 1.138 instance (`100k`: 138, `10k`: 144, `1k`: 151, `20k`: 176, `2k`: 161, `50k`: 216, `5k`: 152).
- **Pembagian Data:** `train`, `valid` (269 ground truth), dan `test` (141 ground truth). *(Catatan: pada split bawaan dataset, kelas `50k` hanya terdapat pada data latih sehingga diuji tambahan secara langsung melalui webcam).*

## Konfigurasi Pelatihan Model
- **Model:** `yolo11n.pt` (transfer learning Ultralytics)
- **Parameter:** `epochs=100`, `patience=20`, `imgsz=640`, `batch=16`, `fliplr=0.0`, `mosaic=1.0` (`close_mosaic=10`)

## Hasil Evaluasi
### Pada Validation Set (Epoch 100)
- **Precision:** `0.9915` (99,15%)
- **Recall:** `1.0000` (100%)
- **mAP@0.5:** `0.9960` (99,60%)
- **mAP@0.5:0.95:** `0.9117` (91,17%)
- **Loss:** `train/box_loss = 0.2761`, `val/box_loss = 0.4427`, `train/cls_loss = 0.1763`, `val/cls_loss = 0.2084`

### Pada Test Set (6 kelas yang tersedia di `test/`)
- **mAP@0.5:** `0.996` (99,6%) — `100k`, `10k`, `1k`, `20k`, `5k` = `1.000`; `2k` = `0.976`
- **F1-Score Puncak:** `0.986` (98,6%) pada threshold `confidence = 0.753` (menjadi dasar pemilihan `CONF_YAKIN = 0.75` pada aplikasi)
- **Confusion Matrix:** `140/141` objek uang terklasifikasi benar (`1` lembar `20k` terlipat keliru terbaca `1k`), dengan `62` *false positive* pada latar belakang.

## Cara Menjalankan Aplikasi Secara Lokal
1. Pastikan Python 3.10+ terpasang, lalu install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Pastikan `best.pt` berada di folder yang sama dengan `app.py`, lalu jalankan:
   ```bash
   python app.py
   ```
3. Buka browser dan akses `http://127.0.0.1:5000`, sentuh layar untuk mengaktifkan kamera dan suara.