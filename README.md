# Klasifikasi Aktivitas Latihan Otot Punggung (TA Albert)

Klasifikasi 3 latihan otot punggung (Lat Pulldown, Seated Cable Row, Bent Over) dari **pola gerakan**, memakai MediaPipe Pose dan tiga model sekuens: **LSTM**, **Bi-LSTM**, dan **ConvLSTM**.

## Urutan menjalankan

Kernel: **Python (TA Albert)** (`.venv`). Jalankan dari atas ke bawah (*Run All*).

| No | Notebook | Isi | Perkiraan waktu |
|---|---|---|---|
| 1 | `1_preprocessing.ipynb` | Video → keypoints → pembersihan → fitur Skema A & B → split subjek | ± 10 menit (MediaPipe dilewati jika keypoints sudah ada) |
| 2 | `2_training.ipynb` | Tuning per fold, training, dan evaluasi **LSTM, Bi-LSTM, ConvLSTM** (3 varian fitur) serta pembanding Logistic Regression, SVM, Random Forest | ± 2–4 jam |
| 3 | `3_grafik_paper.ipynb` | Grafik hasil untuk paper (akurasi urutan asli vs acak, heatmap per subjek, confusion matrix) | ± 1 menit |

Notebook 2 membaca fitur hasil notebook 1, dan notebook 3 membaca hasil notebook 2. Progres training dapat dipantau di terminal: `tail -f results/progress.log`.

## Skema fitur

Kedua skema hanya berisi **gerakan**: nilai dikurangi rata-ratanya dalam video (postur dasar hilang), lalu ditambah kecepatan (selisih antar frame).

| Skema | Bahan dasar | Fitur per frame |
|---|---|---|
| **A: gerakan koordinat keypoint** | (x, y) 13 keypoints, dipusatkan di pinggul & dibagi panjang badan | 26 perubahan + 26 kecepatan = 52 |
| **B: gerakan sudut sendi** | 8 sudut sendi (bahu, siku, pinggul, lutut) | 8 perubahan + 8 kecepatan = 16 |

Setiap video di-*resample* menjadi 60 frame. Evaluasi: Leave-One-Subject-Out 10 fold; pada setiap fold, subjek berikutnya menjadi data validasi untuk memilih hyperparameter, sehingga subjek uji tidak ikut menentukan parameter. Setiap model juga diuji dengan tiga varian fitur: gabungan, posisi saja (`d_*`), dan kecepatan saja (`v_*`). Data tanpa augmentasi.

## Struktur folder

```
Tugas Akhir - Albert/
├── 1_preprocessing.ipynb
├── 2_training.ipynb
├── 3_grafik_paper.ipynb
├── paper/figures/                gambar hasil notebook 3 (naskah paper tidak di-push)
│
├── raw_dataset/                  video asli: <kelas>/<subjek>/*.mp4 (240 video, tidak di-push)
├── models/                       model MediaPipe (pose_landmarker_full.task)
│
├── data/                         dibuat oleh notebook 1
│   ├── metadata.csv              data setiap video (resolusi, FPS, durasi, file kembar)
│   ├── keypoints_raw/            33 titik tubuh per frame hasil MediaPipe
│   ├── keypoints_clean/          setelah interpolasi frame hilang
│   ├── features/
│   │   ├── keypoints/            13 keypoints × (x, y, z, visibility) per frame
│   │   ├── skema_A/              fitur gerakan koordinat keypoint (52 kolom)
│   │   ├── skema_B/              fitur gerakan sudut sendi (16 kolom)
│   │   └── index.csv             daftar video, label, subjek, lokasi file
│   └── splits.json               pembagian subjek (LOSO 10 fold)
│
├── qa/                           bahan pemeriksaan visual (notebook 1)
│   ├── first_frames/             grid frame pertama per kelas (tidak di-push)
│   ├── overlay/                  video marking keypoints (tidak di-push)
│   └── missing_report.csv        laporan frame hilang per video
│
└── results/                      dibuat oleh notebook 2 (ketiga model dalam satu folder)
    ├── grid_search.csv           hasil tuning setiap fold (fold × model × skema × varian fitur × lr × batch × epoch)
    ├── runs.csv                  metrik setiap fold dengan konfigurasi terpilih (akurasi, presisi, recall, F1, urutan acak)
    ├── predictions.csv           prediksi setiap video uji (bahan confusion matrix)
    ├── histories.json            loss & akurasi per epoch (bahan learning curve)
    ├── baseline.csv              pembanding Logistic Regression, SVM, Random Forest tanpa urutan
    ├── summary.csv               ringkasan per model & skema (varian fitur gabungan)
    ├── ablation.csv              perbandingan varian fitur gabungan, posisi, kecepatan
    ├── model_comparison.csv      akurasi seluruh model dan pembanding
    └── figures/                  learning curve, confusion matrix, grafik perbandingan
```
