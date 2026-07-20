# SISTECH 2026 — MLOps Hands-On 2: Modeling & Continual Learning (Risk Score)

Melanjutkan Hands-On 1: dari dataset fitur + label Risk Score (0–100) per unit (sel grid × hari × jam) di District 11 Chicago, kini dibangun mesin prediksinya — model regresi yang memetakan fitur ruang-waktu menjadi Risk Score — beserta pipeline continual learning: deteksi data drift, checkpoint retraining bersyarat, dan model versioning ringan.

Karena dataset unit HO1 tidak lagi memiliki sumbu waktu (sudah teragregasi per sel × hari × jam), seluruh pipeline HO1 dibungkus sebagai satu fungsi `build_units(events)` dan simulasi continual learning dijalankan di level event mentah (32.707 event, 2024-01-01 sampai 2026-07-07). Fungsi yang sama dipanggil di setiap tahap, sehingga representasi fitur di semua checkpoint dijamin identik. Verifikasi: dataset unit penuh yang dibangun ulang menghasilkan 27.440 baris dengan distribusi Risk Score (mean 48,19; median 48,96; std 14,20) yang konsisten dengan HO1, dan 0,0 persen baris jatuh ke severity default.

## 1. Baseline & Feature Vector Assembly

### 1.1 Baseline

Baseline yang dipakai adalah rata-rata historis Risk Score per sel grid dari data training, dengan fallback berjenjang: jika sel belum pernah terlihat, mundur ke rata-rata per slot waktu (dow × jam); jika slot juga baru, mundur ke rata-rata global.

Justifikasinya: tanpa melatih model ML apa pun, prediksi paling logis untuk risiko suatu lokasi-waktu adalah "seberapa berisiko tempat ini biasanya" — persis definisi rata-rata historis per sel. Baseline ini sengaja dibuat kuat, karena EDA di HO1 menunjukkan risiko sangat ditentukan lokasi (hotspot menggumpal di segelintir sel), sehingga model ML dipaksa membuktikan nilai tambahnya pada dimensi yang tidak ditangkap baseline, yaitu interaksi ruang × waktu. Hierarki fallback juga meniru cara sistem serving nyata menghadapi lokasi yang belum punya riwayat.

### 1.2 Feature Vector

Fitur dirangkai dalam satu list konstan `FEATURES` yang dipakai identik di training, evaluasi, dan seluruh checkpoint continual learning — menjamin konsistensi representasi training vs serving.

| Fitur | Alasan |
|---|---|
| `lat_r`, `lon_r` | posisi sel; risiko bersifat sangat spasial (hotspot) |
| `hour_sin/cos`, `dow_sin/cos` | waktu siklikal — 23:00 berdekatan dengan 00:00 (diverifikasi di HO1) |
| `crime_count` | intensitas kejadian historis pada unit |
| `mean_severity` | tingkat keparahan tipikal unit |

Perlakuan khusus: `dow` dan `hour` mentah tidak diikutkan (redundan dengan sin/cos dan menyesatkan secara ordinal), `cell_id` string tidak diikutkan (informasinya sudah terwakili koordinat kontinu), dan tidak ada feature scaling karena Random Forest tidak memerlukannya — sekaligus menghilangkan satu sumber inkonsistensi training-serving (scaler yang harus disinkronkan). Dicatat jujur bahwa `crime_count` dan `mean_severity` ikut membentuk label di HO1 (konsekuensi pseudo-labeling); keduanya tetap sah sebagai fitur karena saat serving dapat dihitung dari riwayat yang tersedia sebelum prediksi.

## 2. Model Training & Evaluation

### 2.1 Pilihan Model: Random Forest Regressor

Dipilih berdasarkan karakteristik data, bukan popularitas:

1. Hubungan non-linear dan interaksi kuat. Risiko adalah interaksi ruang × waktu — sel yang sama bisa aman di pagi hari dan rawan di malam hari. Regresi linear memaksa efek aditif; ensemble pohon menangkap interaksi lewat split bertingkat.
2. Efek spasial berbentuk wilayah, bukan gradien. Pengaruh `lat_r`/`lon_r` berupa kantong-kantong hotspot; pohon keputusan mempartisi ruang persis seperti itu.
3. Bebas asumsi distribusi. Tidak ada asumsi linearitas atau normalitas residual yang perlu diverifikasi, dan skala fitur campuran (koordinat vs count) bukan masalah.
4. Robust terhadap outlier `crime_count` yang skewed, dengan varians diredam averaging antar pohon (bagging).

### 2.2 Hasil Evaluasi

Diukur pada test set 20% (5.488 unit) yang tidak pernah dilihat model saat training (train 21.952 unit, split `random_state=42`). Tiga metrik dipakai karena mengukur hal berbeda: MAE (rata-rata besar kesalahan dalam satuan Risk Score, paling mudah diinterpretasi), RMSE (menghukum kesalahan besar lebih berat — salah besar di hotspot lebih berbahaya), dan R² (proporsi variasi yang dijelaskan).

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Baseline (mean per sel) | 10,534 | 13,263 | 0,113 |
| Random Forest | 8,125 | 10,366 | 0,458 |

Analisis. Random Forest menurunkan MAE sebesar 22,9 persen dibanding baseline (10,53 menjadi 8,13) dan menaikkan R² dari 0,113 menjadi 0,458. Ini membuktikan interaksi ruang-waktu memang membawa informasi di luar rata-rata per lokasi: baseline hanya tahu "sel ini biasanya seberapa berisiko", sedangkan model bisa membedakan risiko sel yang sama pada jam dan hari berbeda. Di sisi lain, R² 0,458 menunjukkan hampir separuh variasi Risk Score belum terjelaskan — wajar, karena label dibentuk lewat spatial smoothing antar sel tetangga sehingga nilai satu unit dipengaruhi sel lain yang tidak sepenuhnya terwakili fitur unit itu sendiri. Rata-rata kesalahan sekitar 8 poin pada skala 0–100 (std label 14,2) cukup untuk membedakan kelas risiko rendah, sedang, dan tinggi, yang memang menjadi tujuan praktis sistem ini.

## 3. Continual Learning — Narasi Perjalanan Model

### 3.1 Desain Simulasi

Skenario: 50 persen event pertama secara kronologis (16.353 event, 2024-01-01 sampai 2025-03-20) menjadi data awal model v1. Sisa data dibagi 4 batch berukuran sama (± 4.088 event, masing-masing mencakup sekitar 3,5–4,5 bulan) yang "datang" berurutan. Setiap batch masuk memicu satu checkpoint dengan alur: deteksi drift → retraining terjadwal pada data kumulatif yang diperluas → evaluasi candidate vs current pada test set yang sama → keputusan deployment → pencatatan registry.

### 3.2 Deteksi Drift dan Justifikasi Threshold

Drift diukur dengan PSI (Population Stability Index) antara distribusi batch baru dan data training model aktif, pada lima kolom: `hour`, `dow`, `severity`, `Latitude`, `Longitude` — mencakup dimensi waktu, keparahan, dan ruang. PSI dipilih karena sederhana, bekerja untuk fitur numerik maupun diskrit lewat binning kuantil, dan punya konvensi interpretasi yang mapan di industri: PSI < 0,10 stabil, 0,10–0,25 drift moderat, > 0,25 drift besar. Threshold ini diadopsi apa adanya dari konvensi tersebut alih-alih dikarang sendiri, agar mudah dipertanggungjawabkan.

Retraining dijadwalkan di setiap checkpoint, bukan hanya saat drift terdeteksi, dengan dua alasan: (1) label pseudo bergeser setiap kali reference date maju sehingga model perlu mengikuti, dan (2) melatih candidate itu murah, sedangkan keputusan deployment tetap dijaga gerbang evaluasi. Status drift dicatat sebagai konteks setiap keputusan.

### 3.3 Kriteria Deployment

Model baru tidak otomatis menggantikan model lama. Current dan candidate diadu pada test set yang sama (split tetap `random_state=42` dari data kumulatif terkini, sehingga perbandingannya apple-to-apple pada kondisi data terbaru). Candidate dideploy hanya jika MAE candidate ≤ MAE current × 1,02. Toleransi 2 persen dipakai agar sistem tidak menolak pembaruan hanya karena noise sampling kecil — model yang setara performanya tetapi dilatih pada data lebih baru dan lebih lengkap lebih layak dipertahankan — namun tetap menolak kemunduran nyata. Jika candidate lebih buruk melebihi toleransi, model lama dipertahankan dan penolakan dicatat di registry beserta alasannya.

### 3.4 Perjalanan Model

| Versi | Data sampai | Event | Unit | Drift (max PSI) | MAE candidate | MAE current | Keputusan |
|---|---|---|---|---|---|---|---|
| v1 | 2025-03-20 | 16.353 | 14.732 | — | 8,240 | — | DEPLOYED (model awal) |
| v2 | 2025-07-08 | 20.441 | 18.020 | 0,013 (STABIL) | 8,669 | 7,305 | REJECTED |
| v3 | 2025-10-28 | 24.530 | 21.223 | 0,023 (STABIL) | 8,560 | 8,854 | DEPLOYED |
| v4 | 2026-03-15 | 28.618 | 24.389 | 0,016 (STABIL) | 7,667 | 7,153 | REJECTED |
| v5 | 2026-07-07 | 32.707 | 27.440 | 0,041 (STABIL) | 8,125 | 8,014 | DEPLOYED |

Narasi per checkpoint:

Checkpoint 1 (v2, REJECTED). Batch Maret–Juli 2025 masuk dengan drift sangat kecil (max PSI 0,013). Candidate yang dilatih pada data diperluas justru mencatat MAE 8,669 — lebih buruk 18,7 persen dari model v1 yang mencetak 7,305 pada test set yang sama, jauh melampaui toleransi 2 persen. Candidate ditolak dan v1 tetap aktif. Ini temuan penting: lebih banyak data tidak otomatis berarti model lebih baik, apalagi saat distribusi input stabil.

Checkpoint 2 (v3, DEPLOYED). Batch Juli–Oktober 2025 masuk, drift tetap stabil (max PSI 0,023, terbesar di `Longitude`). Kali ini performa v1 di test terbaru mulai melemah (MAE 8,854) — konsisten dengan bergesernya label seiring reference date maju — sedangkan candidate mencetak 8,560, lebih baik secara langsung. v3 dideploy menggantikan v1 setelah v1 bertahan dua checkpoint.

Checkpoint 3 (v4, REJECTED). Batch Oktober 2025–Maret 2026 masuk (max PSI 0,016). Model v3 tampil sangat baik di test terbaru (MAE 7,153), dan candidate v4 (7,667) tidak mampu menyamainya dalam batas toleransi. v4 ditolak, v3 dipertahankan.

Checkpoint 4 (v5, DEPLOYED). Batch terakhir Maret–Juli 2026 masuk dengan sinyal drift tertinggi sepanjang simulasi pada `severity` (PSI 0,041) — masih kategori stabil, tetapi menunjukkan komposisi keparahan kejahatan mulai bergeser di periode terbaru. Candidate v5 mencetak MAE 8,125 melawan 8,014 milik v3, selisih 1,4 persen yang berada di dalam toleransi 2 persen. v5 dideploy: performanya setara, tetapi ia dilatih pada seluruh 32.707 event termasuk periode terbaru yang mulai menunjukkan pergeseran severity, sehingga lebih siap menghadapi data yang akan datang. Inilah fungsi toleransi: tanpa ambang itu, sistem akan terjebak pada model lama hanya karena selisih noise-level.

Model aktif di akhir simulasi: v5, dengan MAE 8,125, RMSE 10,366, R² 0,458 pada test set penuh — identik dengan hasil evaluasi di Bagian 2, karena v5 memakai seluruh data.

Pola yang menonjol dari lima versi: (1) drift antar batch selalu stabil (max PSI 0,013–0,041, semuanya jauh di bawah ambang 0,10), menunjukkan pola kejahatan District 11 relatif konsisten sepanjang 2024–2026, sehingga gerbang deployment berbasis performa — bukan drift — yang menjadi penentu keputusan; (2) dua dari empat retrain ditolak, membuktikan gerbang evaluasi bekerja mencegah kemunduran masuk "produksi"; dan (3) sinyal severity yang merangkak naik di batch terakhir adalah kandidat drift pertama yang patut dipantau seandainya data terus mengalir.

## 4. Rekam Jejak Versi Model

Registry disimpan dalam dua format yang konsisten di semua versi: `model_registry.json` (detail lengkap, termasuk PSI per fitur untuk setiap checkpoint) dan `model_registry.csv` (ringkas). Setiap entri mencatat: versi, status (DEPLOYED/REJECTED), alasan keputusan, rentang tanggal data, jumlah event dan unit, metrik (MAE, RMSE, R²), MAE model current sebagai pembanding, serta status drift. Semua artefak model — termasuk v2 dan v4 yang ditolak — tersimpan di `models/vN.joblib`, ditambah `models/model_active.joblib` dan `models/active_version.txt` sebagai penunjuk model produksi. Dengan ini riwayat model dapat dipahami siapa pun tanpa membongkar kode.

## 5. Refleksi (Kendala dan Solusi)

Dataset HO1 tidak punya sumbu waktu. Continual learning butuh batch kronologis, sedangkan `features_labels.csv` sudah teragregasi per sel × hari × jam. Solusinya membungkus pipeline HO1 sebagai fungsi `build_units(events)` dan menjalankan simulasi di level event mentah — sekaligus menjamin representasi identik di semua checkpoint dan terverifikasi lewat jumlah unit yang sama persis (27.440).

Candidate tidak selalu lebih baik. Dua dari empat retrain (v2 dan v4) menghasilkan MAE lebih buruk dari model aktif meski dilatih dengan data lebih banyak. Gerbang deployment dengan toleransi 2 persen mencegah kemunduran ini masuk produksi, dan setiap penolakan tercatat di registry. Sebaliknya, toleransi yang sama memungkinkan v5 dideploy meski selisih MAE-nya +1,4 persen, karena kesegaran data lebih bernilai daripada selisih noise-level.

Label ikut bergeser bersama data. Karena reference date temporal decay selalu mengikuti tanggal maksimum data, setiap batch baru mengubah bobot seluruh kejadian lama, sehingga performa model lama di test terbaru berfluktuasi (MAE v1 bergerak 7,305 → 8,854 antar checkpoint). Ini disadari sebagai sifat bawaan pseudo-labeling dan justru menjadi alasan retraining dijadwalkan setiap checkpoint.

Yang masih bisa ditingkatkan: validasi silang temporal (train di masa lalu, uji di masa depan) sebagai skema evaluasi tambahan; tuning hyperparameter Random Forest; drift detection di level prediksi/label (concept drift), bukan hanya distribusi input; serta trigger retraining berbasis kombinasi drift dan degradasi metrik alih-alih jadwal murni.

## 6. Cara Menjalankan

Buka `HO2_MLOps_CutKheysaSakbania.ipynb` di Google Colab, mount Google Drive, sesuaikan `OUTPUT` (path CSV Chicago Crimes) pada cell KONFIGURASI, lalu Runtime → Run all. Output: folder `models/` (v1–v5, model aktif, penunjuk versi), `model_registry.json`, dan `model_registry.csv`.

## Referensi

Evidently AI, "What is data drift in ML". Scikit-learn, Metrics and scoring: model evaluation. Scikit-learn, Ensemble methods (RandomForestRegressor). Konvensi threshold PSI dari praktik credit scoring dan model monitoring.
