# Sistem Deteksi Lowongan Kerja Palsu (Fake Job Posting)

Aplikasi web **JobGuard** berbasis **Django** dan **Machine Learning (Scikit-Learn + NLP TF-IDF)** untuk mendeteksi indikasi penipuan pada iklan lowongan kerja secara otomatis dari kombinasi teks iklan dan metadata rekrutmen, lengkap dengan estimasi probabilitas risiko, saran verifikasi keamanan bagi pelamar, riwayat pemeriksaan di SQLite, serta halaman evaluasi model yang transparan.

---

## Masalah yang diselesaikan

Maraknya iklan lowongan kerja fiktif di portal daring dan media sosial berisiko menimbulkan penipuan finansial (permintaan biaya administrasi, pembelian peralatan di muka, maupun pencurian identitas pribadi seperti KTP dan rekening). Menelaah keaslian setiap lowongan secara manual membutuhkan kejelian tinggi karena pelaku kerap meniru format lowongan profesional.

Aplikasi ini menyelesaikan masalah tersebut melalui **klasifikasi otomatis berbasis NLP & metadata rekrutmen**: pengguna cukup memasukkan judul lowongan, metadata (tipe kerja, level pengalaman, keberadaan logo perusahaan, pertanyaan *screening*, dan status kerja *remote*), serta teks deskripsi lowongan untuk memperoleh klasifikasi **LOWONGAN ASLI** atau **TERINDIKASI PALSU**, probabilitas penipuan (%), tingkat risiko (`Rendah` `< 35%`, `Sedang` `35%–69%`, `Tinggi` `>= 70%`), serta rekomendasi tindakan verifikasi keamanan sebelum melamar.

---

## Dataset

- **Nama Dataset:** Employment Scam Aegean Dataset (EMSCAD)
- **Sumber Kaggle:** https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
- **Lisensi:** CC0: Public Domain
- **Lokasi File Lokal:** `data/fake_job_postings.csv`
- **Jumlah Data:** **17.880 baris** dan **18 kolom mentah**, dengan ketimpangan kelas (*class imbalance*) yang signifikan:
  - Lowongan Asli (`fraudulent = 0`): **17.014 baris (95,16%)**
  - Lowongan Palsu (`fraudulent = 1`): **866 baris (4,84%)**

### Fitur yang Digunakan & Penanganan *Missing Values*

Kolom identifier `job_id` dihapus sebelum pelatihan agar model tidak menghafal nomor urut iklan. Model memanfaatkan **5 kolom teks** yang digabung menjadi satu fitur `combined_text` (sel kosong diisi `""`) serta **5 fitur metadata terstruktur** (kolom kategorikal kosong diisi `"Unknown"`):

| Kelompok | Kolom | Tipe | Jumlah Missing Mentah | Penanganan & Peran |
|---|---|---|---:|---|
| Teks Gabungan | `title` | Teks | 0 | Judul posisi pekerjaan |
| Teks Gabungan | `company_profile` | Teks | 3.308 | Diisi `""` bila kosong; ketiadaan profil sering menjadi sinyal risiko |
| Teks Gabungan | `description` | Teks | 1 | Diisi `""` bila kosong; uraian tugas & informasi tawaran kerja |
| Teks Gabungan | `requirements` | Teks | 2.696 | Diisi `""` bila kosong; kualifikasi pelamar |
| Teks Gabungan | `benefits` | Teks | 7.212 | Diisi `""` bila kosong; fasilitas & kompensasi yang dijanjikan |
| Metadata Kategorikal | `employment_type` | Kategorikal | 3.471 | Diisi `"Unknown"` bila kosong (`Full-time`, `Part-time`, `Contract`, `Temporary`, `Other`, `Unknown`) |
| Metadata Kategorikal | `required_experience` | Kategorikal | 7.050 | Diisi `"Unknown"` bila kosong (`Entry level`, `Associate`, `Mid-Senior level`, `Director`, `Executive`, `Internship`, `Not Applicable`, `Unknown`) |
| Metadata Biner | `telecommuting` | Biner (`0`/`1`) | 0 | Penanda lowongan kerja *remote* |
| Metadata Biner | `has_company_logo` | Biner (`0`/`1`) | 0 | Penanda keberadaan logo perusahaan |
| Metadata Biner | `has_questions` | Biner (`0`/`1`) | 0 | Penanda keberadaan pertanyaan *screening* |
| **Target** | **`fraudulent`** | **Biner (`0`/`1`)** | **0** | `0` = Lowongan Asli, `1` = Lowongan Palsu |

---

## Metode

Seluruh alur preprocessing, pelatihan, dan evaluasi ditulis secara modular dari nol di `ml/train.py`, lalu diintegrasikan ke Django melalui `detector/ml_service.py`:

1. **Pembersihan Teks & Pencegahan *Data Leakage*:**
   - Kolom `job_id` dibuang; 5 kolom teks digabung menjadi `combined_text` lalu dinormalisasi (*lowercase* dan penyatuan *whitespace*).
   - Data terlebih dahulu dibagi menggunakan **Stratified Train/Test Split 80:20** (`stratify=y`, `random_state=42`) menjadi **14.304 data latih** (693 kasus palsu) dan **3.576 data uji** (3.403 asli; 173 kasus palsu) **sebelum** fitting `TfidfVectorizer` maupun `OneHotEncoder`.
2. **Pipeline Preprocessing (`ColumnTransformer` + `Pipeline`):**
   - `combined_text` -> `TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words='english', sublinear_tf=True)`.
   - `employment_type` & `required_experience` -> `OneHotEncoder(handle_unknown='ignore')`.
   - `telecommuting`, `has_company_logo`, `has_questions` -> `passthrough`.
3. **Penanganan *Class Imbalance* & Perbandingan 2 Model:**
   - **Model Utama — `LogisticRegression`** (`class_weight='balanced'`, `max_iter=1000`, `C=2.0`, `random_state=42`): memberi penalti lebih tinggi ketika kasus minoritas (lowongan palsu 4,84%) salah diklasifikasikan.
   - **Model Pembanding — `ComplementNB`** (`alpha=0.5`): varian Multinomial Naive Bayes yang dirancang khusus untuk klasifikasi teks dengan ketimpangan kelas tinggi.
   - Model dengan **F1-Score (kelas Palsu)** tertinggi otomatis dipilih sebagai model final (`artifacts/fake_job_model.pkl`).
4. **Integrasi Aplikasi Web Django (`fakejob_project` & `detector`):**
   - `detector/ml_service.py`: memuat `artifacts/fake_job_model.pkl` via `@lru_cache`, menyusun `DataFrame` input sesuai skema training, menghitung kelas + probabilitas (%), memetakan kategori risiko (`Rendah` `< 35%`, `Sedang` `35%–69%`, `Tinggi` `>= 70%`), serta menyusun rekomendasi keamanan.
   - `detector/forms.py` & `detector/models.py`: validasi formulir Bahasa Indonesia (`JobPostingForm`) dan penyimpanan histori pemeriksaan (`JobCheckHistory`).
   - Antarmuka single-page **JobGuard** (`/` & `/evaluasi/`, 100% *offline-safe* tanpa CDN eksternal) dengan tombol preset uji cepat, badge status input dinamis, panel hasil prediksi instan, grafik interaktif dengan modal zoom, pencarian riwayat, serta aksi hapus ber-CSRF.

---

## Hasil & evaluasi

Berikut hasil evaluasi aktual kedua model pada **3.576 data uji** (*test set*) yang tersimpan di `artifacts/metrics.json`:

| Model | Accuracy | Precision (Palsu) | Recall (Palsu) | F1-Score (Palsu) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression (Balanced) (Terpilih)** | **97,23%** | **65,29%** | **91,33%** | **76,14%** | **99,16%** |
| Complement Naive Bayes (Pembanding) | 86,63% | 25,28% | 90,17% | 39,49% | 95,40% |

### Pembacaan Confusion Matrix Model Terbaik (`Logistic Regression (Balanced)`)

Dari **3.576 data uji** (3.403 lowongan asli, 173 lowongan palsu):

| Kondisi Aktual \ Prediksi Model | Prediksi Asli (`0`) | Prediksi Palsu (`1`) |
|---|---:|---:|
| **Aktual Asli (`0`)** | **3.319** (*True Negative* / TN) | **84** (*False Positive* / FP) |
| **Aktual Palsu (`1`)** | **15** (*False Negative* / FN) | **158** (*True Positive* / TP) |

- **True Positive (TP = 158) & Recall (91,33%):** Dari 173 lowongan palsu pada data uji, model berhasil menangkap **158 kasus** sehingga mayoritas penipuan rekrutmen dapat dicegah sebelum pelamar dirugikan.
- **False Negative (FN = 15):** Hanya 15 lowongan palsu yang lolos klasifikasi (misalnya iklan palsu yang menyalin teks sangat rapi tanpa kata pemicu umum).
- **False Positive (FP = 84) & Precision (65,29%):** Terdapat 84 lowongan asli yang ditandai sebagai peringatan palsu — jauh lebih presisi dibandingkan model pembanding `ComplementNB` yang memicu **461 peringatan palsu** (`Precision` 25,28%).
- **Top Kata & Fitur Indikator Palsu (`feature_importance.png`):** Koefisien log-odds positif tertinggi pada kelas palsu didominasi token TF-IDF seperti **`"link"` (`+6,16`)**, **`"high school"` (`+4,57`)**, **`"000"` (`+4,52`)**, **`"aptitude"` (`+4,29`)**, **`"money"` (`+4,18`)**, **`"data entry"` (`+3,89`)**, **`"leveraging"` (`+3,64`)**, **`"earn"` (`+3,56`)**, **`"signing"` (`+3,35`)**, dan **`"compensation package"` (`+3,24`)** — mencerminkan pola umum iklan penipuan seperti ajakan klik tautan eksternal, janji uang cepat/gaji ribuan dolar tanpa pengalaman, serta pekerjaan *data entry* berbonus instan.

Visualisasi lengkap ditampilkan langsung di Seksi `02 / 03` halaman utama `/` dan `/evaluasi/` melalui `detector/static/detector/confusion_matrix.png` dan `detector/static/detector/feature_importance.png`.

---

## Cara menjalankan

1. **Siapkan virtual environment & instal dependensi:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. **Latih & evaluasi model NLP/ML (menghasilkan `artifacts/` dan grafik PNG):**
   ```bash
   python ml/train.py
   ```
3. **Jalankan migrasi database & verifikasi sistem Django:**
   ```bash
   python manage.py migrate
   python manage.py check
   python manage.py test -v 2
   ```
4. **Jalankan server web Django:**
   ```bash
   python manage.py runserver
   ```
5. Buka browser ke `http://127.0.0.1:8000/` untuk halaman utama **JobGuard**, dan `http://127.0.0.1:8000/evaluasi/` untuk halaman detail evaluasi model.

---

## Refleksi singkat

- **Apa yang berhasil:** Kombinasi `TfidfVectorizer` (unigram + bigram, *sublinear TF*) dan metadata terstruktur melalui `ColumnTransformer` dengan `LogisticRegression(class_weight='balanced')` menghasilkan pemisahan yang kuat (**ROC-AUC 99,16%**, **F1-Score 76,14%**, **Recall 91,33%**) sekaligus menjaga *False Positive* tetap rendah (84 dari 3.403 lowongan asli) dibanding *baseline* `ComplementNB` (461 FP). Integrasi penuh ke aplikasi web Django berjalan bersih, modular, dan 100% *offline-safe*.
- **Keterbatasan:**
  1. **Dominasi Bahasa Inggris:** Korpus EMSCAD berisi iklan lowongan berbahasa Inggris dan `TfidfVectorizer` memakai `stop_words='english'`, sehingga teks iklan yang sepenuhnya berbahasa Indonesia belum memiliki kosakata TF-IDF yang terlatih baik.
  2. **Ketidakseimbangan Kelas (4,84%):** Masih terdapat 15 kasus lowongan palsu yang lolos (*False Negative*) dan 84 lowongan asli yang tertandai sebagai risiko (*False Positive*), terutama bila deskripsi asli juga mengandung kata gaji/tautan lamaran.
  3. **Ketergantungan Pola Kata Permukaan:** TF-IDF menangkap frekuensi n-gram secara statistik dan belum memahami konteks semantik mendalam ketika penipu menyusun kalimat korporat yang sangat rapi.
- **Rencana perbaikan ke depan:** Menambahkan dataset lowongan kerja berbahasa Indonesia (multilingual/bilingual), melakukan kalibrasi probabilitas serta *threshold tuning* berbasis preferensi pengguna, dan mengeksplorasi *fine-tuning* model bahasa berbasis Transformer (seperti DistilBERT / IndoBERT) disertai penjelasan kata pemicu langsung pada setiap prediksi di UI.

---

## Link Video Presentasi

[TEMPEL_LINK_GOOGLE_DRIVE_ATAU_YOUTUBE_UNLISTED_DI_SINI]
