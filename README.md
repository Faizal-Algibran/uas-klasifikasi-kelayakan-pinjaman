# Sistem Klasifikasi Kelayakan Pinjaman Nasabah Berdasarkan Pendapatan, Utang, dan Riwayat Kredit Menggunakan Decision Tree

## Masalah yang diselesaikan
Mengklasifikasikan status kelayakan pengajuan pinjaman (`Approved` atau `Rejected`) berdasarkan fitur pendapatan tahunan (`income_annum`), jumlah pinjaman (`loan_amount`), dan skor riwayat kredit (`cibil_score`) menggunakan algoritma Decision Tree.

## Dataset
Sumber: Loan Approval Dataset (`loan_approval_dataset.csv`) — [https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset]
Lisensi: [https://www.mit.edu/~amini/LICENSE.md]
Jumlah data: 4269 baris (13 kolom awal; menggunakan 3 fitur utama dan 1 target `loan_status`)

## Metode
Klasifikasi menggunakan `DecisionTreeClassifier` (`scikit-learn`) dengan `max_depth=3` (dapat diatur melalui sidebar) dan pembagian data `train_test_split` (`80%` data latih, `20%` data uji, `random_state=42`, `stratify=y`).

## Hasil & evaluasi
Pada pembagian data uji (854 baris), model dengan `max_depth=3` memperoleh akurasi **95,67%** beserta metrik *precision*, *recall*, dan *f1-score* serta visualisasi pohon keputusan pada aplikasi.

## Cara menjalankan
Langkah instalasi pip install -r requirements.txt dan perintah python manage.py runserver

## Refleksi singkat
- Hal yang berhasil: preprocessing pembersihan spasi nama/nilai kolom, pembagian train/test split, evaluasi metrik klasifikasi, visualisasi pohon keputusan, dan simulasi prediksi berjalan lancar di Streamlit.
- Keterbatasan: model baru menggunakan 3 fitur utama dan belum menguji seluruh fitur aset/rasio cicilan secara mendalam maupun membandingkan dengan algoritma klasifikasi lain.
- Rencana perbaikan: menambahkan fitur rasio pinjaman terhadap pendapatan/aset dan membandingkan performa dengan algoritma lain seperti KNN atau kedalaman pohon yang berbeda.