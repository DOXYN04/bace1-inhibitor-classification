# Klasifikasi Aktivitas Inhibitor Enzim BACE-1 Menggunakan Machine Learning

Dokumentasi proyek **Evaluasi Capaian Pembelajaran Akhir Semester (ECP-AS)** Mata Kuliah **Bioinformatika (123210803)** — Program Studi Informatika, UPN "Veteran" Yogyakarta.

- **Nama:** M. Diandra Al Fashya Munandar
- **NIM:** 123240022
- **Kelas:** IF-A 

## Ringkasan Metodologi
1. **Dataset & Representasi Molekul:** Ekstraksi 14 deskriptor fisikokimia dan topologi molekuler menggunakan **RDKit** dari dataset MoleculeNet BACE (`bace.csv`), dipartisi secara deterministik berbasis **Bemis–Murcko scaffold** menjadi `BACE_train.csv` ($n = 1.210$, 5 *fold*) dan `BACE_test.csv` ($n = 303$).
2. **Validasi Silang & Pencegahan Data Leakage:** Evaluasi *5-fold cross-validation* membandingkan **Majority Baseline**, **Random Forest** (`n_estimators=100`, `random_state=42`), dan **SVM Kernel RBF** (`C=1.0`, `gamma='scale'` dengan `StandardScaler` di dalam setiap lipatan latih).
3. **Penguncian Model & Uji Akhir:** **Random Forest** dikunci sebagai model terbaik berdasarkan **F1-score kelas positif tertinggi (`0,7329`)** pada CV sebelum membuka `BACE_test.csv`, lalu dilatih ulang pada 100% data latih dan diuji satu kali pada data uji.

## Rekapitulasi Hasil Evaluasi (Proporsi)

| Tahap / Model | TP | TN | FP | FN | Accuracy | Precision | Recall | Specificity | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Majority Baseline (CV)** | 93 | 475 | 149 | 493 | 0,4694 | 0,3843 | 0,1587 | 0,7612 | 0,2246 |
| **CV-Random Forest** | 424 | 477 | 147 | 162 | 0,7446 | 0,7426 | 0,7235 | 0,7644 | **0,7329** |
| **CV-SVM (RBF)** | 447 | 418 | 206 | 139 | 0,7149 | 0,6845 | 0,7628 | 0,6699 | 0,7215 |
| **Test - Terpilih (RF)** | 66 | 134 | 64 | 39 | 0,6601 | 0,5077 | 0,6286 | 0,6768 | **0,5617** |

## Visualisasi Hasil Eksperimen
- **Distribusi Kelas Target:** `aset_laporan/B2_distribusi_kelas.png`
- **Distribusi Fitur MolWt & TPSA:** `aset_laporan/B4_distribusi_MolWt_TPSA.png`
- **Confusion Matrix Out-of-Fold:** `aset_laporan/E2_confusion_matrix_cv.png`
- **Feature Importance & Stabilitas F1 Antar-Scaffold:** `aset_laporan/F3_insight_analisis.png`

## Cara Menjalankan Skrip
```bash
pip install -r requirements.txt
python ECPAS_Bioinformatika_123240022.py