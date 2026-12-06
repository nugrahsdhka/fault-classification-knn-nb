# Klasifikasi Gangguan (Fault) Saluran Transmisi Tiga Fasa dengan KNN dan Naïve Bayes

Tugas Besar Kecerdasan Buatan, Semester Ganjil 2026/2027, Universitas Telkom.

> **Status: work in progress.** Model utama dan sebagian eksperimen sudah jalan. Eksperimen lanjutan, laporan, dan video presentasi masih dikerjakan. Hasil di bawah masih sementara dan bisa berubah. Lihat bagian [Progress](#progress).

Proyek ini mengklasifikasikan jenis gangguan pada saluran transmisi tenaga listrik tiga fasa berdasarkan nilai arus dan tegangan tiap fasa (`Ia`, `Ib`, `Ic`, `Va`, `Vb`, `Vc`) menggunakan **K-Nearest Neighbors (KNN)** dan **Gaussian Naïve Bayes**. Kelas yang diklasifikasikan:

| Label | Keterangan |
|---|---|
| Normal | Tanpa gangguan |
| LG | Line-to-Ground |
| LL | Line-to-Line |
| LLG | Double Line-to-Ground |
| LLL | Gangguan tiga fasa |
| LLLG | Gangguan tiga fasa ke tanah |

Evaluasi memakai confusion matrix, precision, recall, F1-score, dan cross-validation. Selain model utama, repo ini berisi eksperimen validasi untuk menguji seberapa bisa dipercaya hasilnya.

## Dataset

[Electrical Fault detection and classification](https://www.kaggle.com/datasets/esathyaprakash/electrical-fault-detection-and-classification) (Kaggle, oleh esathyaprakash): kumpulan arus dan tegangan saluran untuk berbagai kondisi gangguan.

File yang dipakai: `classData.csv` (7.861 sampel, 6 kelas).

- Kolom `G, C, B, A` adalah kode biner jenis gangguan. Program menggabungkannya menjadi satu label berdasarkan jumlah fasa yang terlibat (`A+B+C`) dan ada tidaknya ground (`G`).
- Kolom `Ia, Ib, Ic, Va, Vb, Vc` adalah fitur (arus dalam ampere, tegangan dalam per-unit).
- Tidak ada missing value maupun baris duplikat.

| Kelas | Jumlah sampel |
|---|---|
| Normal | 2.365 |
| LLG | 1.134 |
| LLLG | 1.133 |
| LG | 1.129 |
| LLL | 1.096 |
| LL | 1.004 |

## Progress

- [x] Pendaftaran kelompok dan topik
- [x] Pipeline model utama (KNN dan Naïve Bayes)
- [x] Eksperimen validasi 1–6
- [ ] Konfirmasi hasil eksperimen 6 pada split berbasis blok dan cross-validation
- [ ] Eksperimen lanjutan pada LLL vs LLLG (histogram `sum_I`, pengecekan artefak data)
- [ ] Laporan (template dari dosen)
- [ ] Video presentasi kelompok
- [ ] Pengumpulan (deadline 31 Desember 2026)

## Struktur Proyek

```
.
├── Data/
│   └── classData.csv
├── model/                  # model utama
│   ├── main.py             # entry point: load -> EDA -> split -> tuning -> evaluasi
│   ├── config.py           # path dan parameter terpusat
│   ├── data_loader.py      # load CSV dan buat label kelas
│   ├── preprocess.py       # split train/test (stratified)
│   ├── models.py           # KNN (GridSearchCV) dan Gaussian Naive Bayes
│   ├── evaluate.py         # metrik, confusion matrix, cross-validation
│   └── outputs/            # hasil model (grafik dan CSV)
├── eksperimen/
│   ├── experiments.py      # eksperimen validasi dan evaluasi
│   └── outputs/            # hasil eksperimen
└── requirements.txt
```

`eksperimen/` mengimpor kode dari `model/`, jadi kedua folder harus tetap berdampingan.

## Cara Menjalankan

1. Install dependensi:
   ```
   py -m pip install -r requirements.txt
   ```
2. Taruh `classData.csv` di folder `Data/`.
3. Jalankan dari root proyek:
   ```
   py .\model\main.py
   py .\eksperimen\experiments.py
   ```

Hasil grafik dan CSV tersimpan di `model/outputs/` dan `eksperimen/outputs/`.

## Metode

- **Split data**: 80% train, 20% test, stratified, `random_state=42`.
- **KNN**: `StandardScaler` di dalam Pipeline (scaler hanya belajar dari data train), tuning `n_neighbors` 1–15 dan `weights` (uniform/distance) dengan GridSearchCV 5-fold, skor F1-macro.
- **Naïve Bayes**: Gaussian NB tanpa scaler.
- **Cross-validation**: Stratified 5-fold pada data train.

## Hasil Sementara

Hasil di test set (1.573 sampel) dan cross-validation:

| Model | Accuracy | F1-macro | Accuracy CV (mean ± std) | F1-macro CV (mean ± std) |
|---|---|---|---|---|
| KNN (k=1, uniform) | 0,8868 | 0,8669 | 0,8728 ± 0,0052 | 0,8506 ± 0,0061 |
| Gaussian Naïve Bayes | 0,8086 | 0,7256 | 0,7899 ± 0,0104 | 0,7125 ± 0,0164 |

Pada KNN, empat kelas (Normal, LG, LL, LLG) hampir sempurna (F1 0,99–1,00). Kesalahan terkonsentrasi pada **LLL vs LLLG** (F1 sekitar 0,60). Pada Naïve Bayes, recall LLLG hanya 0,0176 karena hampir semua sampel LLLG ditebak sebagai LLL.

## Eksperimen Validasi (Sementara)

Eksperimen masih bertambah. Semua angka di bawah dari test set dengan satu kali split.

| Eksperimen | Temuan |
|---|---|
| 1. Baseline | Tebakan "selalu kelas terbanyak" hanya 30,1% akurasi, tebakan acak 20,0%. KNN (88,7%) dan NB (80,9%) jauh di atasnya. |
| 2. Split acak vs berbasis blok | Akurasi KNN turun 88,7% → 83,2%, NB 80,9% → 69,3%. Penurunan ini belum tentu murni kebocoran data karena distribusi data test ikut berubah. |
| 3. Statistik LLL vs LLLG | `sum_I = Ia+Ib+Ic` hampir konstan pada LLL (std 0,058) tetapi lebar pada LLLG (std 162). `sum_V` hampir nol pada keduanya. |
| 4. Scaling pada KNN | Dengan scaling 88,68%, tanpa scaling 88,30%. Selisihnya lebih kecil dari std cross-validation. |
| 5. Histogram fitur | Tidak ada fitur yang berdistribusi lonceng, jadi asumsi Gaussian Naïve Bayes tidak terpenuhi. |
| 6. Fitur turunan (`sum_I`, `sum_V`, `max_abs_I`, `max_abs_V`) | KNN turun (88,7% → 86,7%), Naïve Bayes naik (80,9% → 92,1%, F1 LLLG 0,034 → 0,915). |

## Catatan dan Hal yang Belum Terselesaikan

- Hasil eksperimen 6 baru dari satu split, belum dikonfirmasi pada split berbasis blok maupun cross-validation.
- Nilai `sum_I` yang hampir konstan pada LLL kemungkinan merupakan residu atau artefak data. Jika benar, peningkatan Naïve Bayes pada eksperimen 6 memanfaatkan artefak tersebut dan belum tentu berlaku pada data lain. Ini belum diverifikasi.
- KNN memilih k=1, yang rentan terhadap data sampel berurutan dari skenario yang sama.
- Model hanya diuji pada dataset ini, belum pada data dari sumber lain.

## Anggota Kelompok

- Muhammad Athaya Rusman (101032400073)
- Fauzan L. Faturahman (101032400144)
- Dhika Setia Nugraha (101032400055)
