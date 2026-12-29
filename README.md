# Tugas PBO PTM 11 - Data Mining: Prediksi Tingkat IPK Mahasiswa

**Nama:** Lukmanul Hakim | **NIM:** 14523020 | **MK:** PBO2

## Jurnal acuan
Desiani, A., Yahdin, S., & Rodiah, D. (2020). *Prediksi Tingkat Indeks Prestasi Kumulatif Akademik
Mahasiswa dengan Menggunakan Teknik Data Mining*. Jurnal Teknologi Informasi dan Ilmu Komputer (JTIIK),
7(6), 1237-1244. DOI: 10.25126/jtiik.202072493
PDF: https://jtiik.ub.ac.id/index.php/jtiik/article/download/2493/pdf

Metode pada jurnal: **C4.5 (Decision Tree)** dan **Naive Bayes**, evaluasi 10-fold cross validation
(jurnal melaporkan akurasi 75,18% dan 74,47%).

## Dataset
`dataset_ipk_mahasiswa.csv` adalah data **dummy** buatan sendiri, bukan data asli. Strukturnya mengikuti jurnal:
141 data, 9 atribut (jenis kelamin, jam belajar, pendidikan/pekerjaan ayah, pendidikan/pekerjaan ibu,
daerah asal, tempat tinggal, TOEFL), dan label IPK 4 kelas
(1 tidak memuaskan, 2 memuaskan, 3 sangat memuaskan, 4 cumlaude). Kelas cumlaude sengaja dibuat sangat sedikit (7 data)
seperti pada jurnal. Dibuat ulang dengan `python buat_dataset.py` (seed tetap).

## Menjalankan
```bash
python -m pip install -r requirements.txt
python buat_dataset.py   # opsional, membuat ulang dataset
python main.py
```

## Isi program (`main.py`)
1. Memuat dan memvalidasi dataset.
2. Menghitung Entropy, Gain, dan Gain Ratio tiap atribut (rumus C4.5 pada jurnal) untuk menentukan akar pohon.
3. Melatih C4.5 (`DecisionTreeClassifier`, kriteria entropy) dan Naive Bayes (`CategoricalNB`) dengan 10-fold cross validation.
4. Menampilkan confusion matrix, precision, recall, dan akurasi tiap kelas, lalu membandingkan kedua metode.
5. Menyimpan aturan pohon, gambar, dan laporan ke folder `hasil/`, serta contoh prediksi mahasiswa baru.

Catatan: scikit-learn memakai algoritma CART dengan kriteria entropy sebagai pendekatan C4.5
(tidak persis sama, misalnya tidak memakai gain ratio saat membagi).
