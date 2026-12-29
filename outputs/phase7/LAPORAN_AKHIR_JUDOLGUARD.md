# JudolGuard: Klasifikasi Teks Promosi Judi Online Berbahasa Indonesia dengan TF-IDF dan Enam Algoritma Klasik

**Laporan Akhir Proyek Data Mining**

- Nama tim / anggota: **[ISI: nama anggota tim]**
- Kelas: **[ISI: kelas]**
- Dosen pengampu: **[ISI: nama dosen]**
- Tanggal: 25 Desember 2026

> Seluruh angka pada laporan ini berasal dari artefak
> `public/artifacts/*.json` dan tabel yang dibangkitkan langsung darinya
> (`outputs/phase7/REPORT_TABLES.md`, skrip `scripts/report-tables.mjs`),
> sehingga laporan dan aplikasi tidak dapat berbeda angka. Klaim hasil
> berlaku **pada dataset dan protokol ini**, bukan generalisasi dunia nyata.

## 1. Latar Belakang

Promosi judi online menyebar melalui caption media sosial berbahasa
Indonesia, kerap dengan ejaan yang sengaja dikaburkan — huruf diganti angka
(`m0d4l`), dipisah tanda baca atau spasi, memakai homoglyph, emoji, atau
font unicode — agar lolos penyaringan berbasis kata kunci. Pendekatan daftar
kata juga gagal membedakan promosi dari teks peringatan anti-judi yang
menyebut kata yang sama. Proyek ini membangun JudolGuard, aplikasi web yang
mengklasifikasikan teks sebagai promosi judi online (label 1) atau
non-promosi (label 0) dengan model yang **dilatih sendiri** oleh tim,
sebagaimana disyaratkan mata kuliah: tanpa keyword/regex classifier, tanpa
LLM/API, tanpa classifier pretrained, dan tanpa fallback heuristik.

Pertanyaan penelitian: (RQ1) bagaimana menyiapkan dan memproses dataset teks
Indonesia ini; (RQ2) bagaimana kinerja enam algoritma klasik; (RQ3)
bagaimana pengaruh preprocessing dan konfigurasi TF-IDF; (RQ4) algoritma
mana yang terbaik menurut metrik yang dipilih; dan (RQ5) bagaimana
mendeploy model terbaik ke aplikasi web.

## 2. Dataset

Dataset merupakan gabungan dua sumber (keputusan D-011). Sumber pertama
adalah caption asli Facebook/TikTok/X dari Hugging Face
`0xRafie/indonesian-gambling-multimodal-dataset` revisi
`10483c397731af78bb4cb6ef4444bb3386c7e956` (5.028 baris mentah; atribusi
Ekaputra, 2026; metadata dataset card menyebut cc-by-nc-4.0 sedangkan teks
README menyebut CC BY 4.0 — keduanya dicantumkan, penggunaan akademik).
Sumber kedua adalah dataset upload `JudolGuardData` berisi 5.000 teks
template sintetis (42 template) dengan tujuh teknik pengaburan: polos,
kapital, emoji, angka/leet, pemisah huruf, homoglyph, dan font unicode.
Teks template ini bukan caption asli dan selalu dinyatakan sebagai teks
sintetis dalam setiap klaim.

Audit dan cleaning: deduplikasi berdasarkan teks ternormalisasi per sumber
menghapus 400 baris HF (399 duplikat berlabel sama dan 1 baris minoritas dari
satu grup konflik label berisi 4 baris) dan 0 baris upload; tumpang tindih
teks ternormalisasi antar-sumber adalah 0. Hasilnya 9.628 baris bersih
(5.759 label 0, 3.869 label 1). Skema gabungan:
`source, source_id, text, label, platform, teknik, template_id`. Hanya
`text` yang menjadi fitur model; kolom lain adalah metadata analisis untuk
stratifikasi dan holdout, tidak pernah menjadi fitur.

Split dilakukan satu kali, 80/20 stratified berdasarkan label×source dengan
seed 42: train 7.702 baris, test 1.926 baris, tanpa tumpang tindih teks
ternormalisasi. Seluruh template upload muncul di kedua sisi split utama,
sehingga metrik test subset upload diperkirakan terangkat oleh hafalan
template; hal ini diuji secara khusus pada holdout template (Exp 4c) dan
metrik selalu dilaporkan per sumber.

## 3. Metode

### 3.1 Preprocessing

Dua profil dibandingkan. **P-min**: strip HTML, URL→token `url`,
mention→token `user`, casefold, rapikan whitespace. **P-full** menambahkan
normalisasi NFKC (font unicode), pemetaan homoglyph, penggabungan huruf
terpisah (mis. `m.o.d.a.l`, `s t r i k e r`), pemetaan leet
(`m0d4l`→`modal`, jumlah seperti `100rb` dipertahankan), pemetaan slang, dan
penghapusan stopword dengan negasi (`tidak`, `bukan`, `jangan`, `belum`,
`tanpa`) dipertahankan. Setiap langkah bersifat deterministik dan dapat
direproduksi persis di TypeScript; tidak ada stemming yang tidak dapat
direproduksi di browser.

### 3.2 Fitur TF-IDF

Dua konfigurasi dibandingkan: T1 unigram (max_features 20.000) dan T2
unigram+bigram (max_features 30.000), keduanya `min_df=2`, sublinear TF,
token pattern `(?u)\b\w\w+\b` (minimal dua karakter kata), dan normalisasi
L2. TF-IDF selalu berada di dalam sklearn `Pipeline` sehingga vocabulary dan
IDF hanya di-fit pada data train setiap fold — tidak ada leakage dari fold
validasi atau test set.

### 3.3 Algoritma dan protokol eksperimen

Enam algoritma dilatih pada kondisi yang sama: KNN (cosine), Decision Tree,
Random Forest, XGBoost, Multinomial Naive Bayes, dan Linear SVM. Protokol:
Exp 1 baseline parameter default (P-min+T2); Exp 2 dan Exp 3 faktorial
TF-IDF×preprocessing; Exp 5 hyperparameter tuning (grid/randomized search);
pemilihan model berdasarkan CV macro-F1 di train (StratifiedKFold 5, seed
42), seri dipecahkan oleh recall kelas 1, lalu ukuran/kecepatan dan
kemudahan ekspor; model tuned dilatih ulang di full train dan dievaluasi
**tepat satu kali** pada test set, lengkap dengan bootstrap CI95 macro-F1
(1.000 resample) dan PR-AUC. Exp 4 adalah evaluasi robustness terpisah —
holdout platform, teknik, template, dan transfer antar-sumber — yang tidak
pernah dipakai untuk pemilihan model.

## 4. Hasil

## Tabel 1. Ringkasan dataset gabungan

| Besaran | Nilai |
| --- | --- |
| Baris mentah (HF + upload) | 10,028 |
| Baris bersih | 9,628 |
| Label 0 (non-promosi) | 5,759 |
| Label 1 (promosi) | 3,869 |
| HF bersih (0 / 1) | 2,759 / 1,869 |
| Upload bersih (0 / 1) | 3,000 / 2,000 |
| Train / test | 7,702 / 1,926 |
| Kombinasi terpilih | T2+P-full |
| Model terdeploy | linear_svm |

### Tabel 2. Exp 1 — Baseline enam algoritma (parameter default, P-min + TF-IDF T2, CV di train)

| Model | CV macro-F1 | CV recall (kelas 1) | HF macro-F1 | Upload macro-F1 |
| --- | --- | --- | --- | --- |
| linear_svm | 0.9802 ± 0.0029 | 0.9680 | 0.9605 | 0.9984 |
| random_forest | 0.9777 ± 0.0027 | 0.9551 | 0.9583 | 0.9956 |
| multinomial_nb | 0.9727 ± 0.0036 | 0.9486 | 0.9500 | 0.9935 |
| knn | 0.9653 ± 0.0045 | 0.9561 | 0.9333 | 0.9948 |
| xgboost | 0.9649 ± 0.0018 | 0.9244 | 0.9399 | 0.9877 |
| decision_tree | 0.9595 ± 0.0049 | 0.9412 | 0.9280 | 0.9885 |

### Tabel 3. Exp 2 + Exp 3 — Faktorial TF-IDF × preprocessing (CV di train, parameter default)

| Konfigurasi | Rata-rata macro-F1 (6 model) | Model terbaik | Macro-F1 terbaik | Rata-rata HF | Rata-rata upload |
| --- | --- | --- | --- | --- | --- |
| T1+P-min | 0.9689 | linear_svm | 0.9793 ± 0.0034 | 0.9432 | 0.9926 |
| T1+P-full | 0.9734 | linear_svm | 0.9805 ± 0.0024 | 0.9454 | 0.9992 |
| T2+P-min | 0.9701 | linear_svm | 0.9802 ± 0.0029 | 0.9450 | 0.9931 |
| T2+P-full | 0.9743 | linear_svm | 0.9811 ± 0.0028 | 0.9472 | 0.9992 |

Kesimpulan artefak: T2+P-full has the highest mean macro-F1 across models (0.9743) and best model linear_svm at 0.9811; lead over T2+P-min is 0.0042 mean / 0.0009 best.

### Tabel 4. Exp 5 — Hyperparameter tuning (T2 + P-full, CV di train)

| Model | Pencarian | Kandidat | Parameter terbaik | CV macro-F1 | CV recall (kelas 1) |
| --- | --- | --- | --- | --- | --- |
| linear_svm | grid | 14 | {"C":1,"class_weight":"balanced"} | 0.9813 ± 0.0033 | 0.9706 |
| random_forest | randomized | 15 | {"n_estimators":200,"min_samples_split":5,"max_features":"sqrt","max_depth":null} | 0.9803 ± 0.0010 | 0.9609 |
| multinomial_nb | grid | 10 | {"alpha":0.01,"fit_prior":false} | 0.9774 ± 0.0023 | 0.9612 |
| xgboost | randomized | 20 | {"subsample":1,"n_estimators":200,"max_depth":8,"learning_rate":0.2,"colsample_bytree":0.6} | 0.9732 ± 0.0014 | 0.9473 |
| decision_tree | grid | 72 | {"criterion":"gini","max_depth":40,"min_samples_leaf":1,"min_samples_split":5} | 0.9711 ± 0.0049 | 0.9493 |
| knn | randomized | 10 | {"weights":"distance","n_neighbors":15} | 0.9703 ± 0.0046 | 0.9522 |

Aturan pemilihan (plan §7):
- Step 1 highest CV macro-F1: linear_svm 0.9813 +/- 0.0033.
- Step 2 tie pool (within 0.5pt or one std of best): linear_svm (0.9813, recall 0.9706), random_forest (0.9803, recall 0.9609), multinomial_nb (0.9774, recall 0.9612).
- Step 2 tie-break by CV recall class 1: linear_svm recall 0.9706.
- Step 4 deployability (D-005): linear_svm exports trivially to JSON (linear/NB weights).

### Tabel 5. Evaluasi test satu kali (n = 1,926; model tuned dilatih ulang di full train)

| Model | Accuracy | Precision | Recall | F1 | Macro-F1 | CI95 macro-F1 | PR-AUC | TN/FP/FN/TP | Train (s) | Prediksi (ms/teks) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **linear_svm (terdeploy)** | 0.9870 | 0.9947 | 0.9729 | 0.9837 | 0.9864 | [0.9811, 0.9919] | 0.9978 | 1148/4/21/753 | 0.546 | 0.041 |
| random_forest | 0.9839 | 0.9987 | 0.9612 | 0.9796 | 0.9832 | [0.9772, 0.9892] | 0.9968 | 1151/1/30/744 | 5.125 | 0.143 |
| multinomial_nb | 0.9829 | 0.9894 | 0.9677 | 0.9784 | 0.9821 | [0.9761, 0.9881] | 0.9981 | 1144/8/25/749 | 0.562 | 0.04 |
| xgboost | 0.9772 | 0.9932 | 0.9496 | 0.9709 | 0.9761 | [0.9690, 0.9828] | 0.9957 | 1147/5/39/735 | 14.437 | 0.047 |
| decision_tree | 0.9704 | 0.9851 | 0.9406 | 0.9623 | 0.9690 | [0.9608, 0.9771] | 0.9529 | 1141/11/46/728 | 1.066 | 0.039 |
| knn | 0.9668 | 0.9837 | 0.9328 | 0.9576 | 0.9651 | [0.9564, 0.9734] | 0.9955 | 1140/12/52/722 | 0.589 | 0.436 |

Ranking CV: linear_svm > random_forest > multinomial_nb > xgboost > decision_tree > knn.
Ranking test: linear_svm > random_forest > multinomial_nb > xgboost > decision_tree > knn.

#### Tabel 6. Macro-F1 test per sumber

| Model | HF (caption asli) | Upload (template pengaburan) |
| --- | --- | --- |
| linear_svm | 0.9717 | 1.0000 |
| random_forest | 0.9648 | 1.0000 |
| multinomial_nb | 0.9627 | 1.0000 |
| xgboost | 0.9499 | 1.0000 |
| decision_tree | 0.9395 | 0.9958 |
| knn | 0.9268 | 1.0000 |

### Tabel 7. Exp 4 — Holdout generalisasi (model terpilih; evaluasi robustness, bukan untuk pemilihan model)

| Skenario | n train | n test | Accuracy | Precision | Recall | F1 | Macro-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4a_platform_holdout_Facebook | 3,426 | 1,202 | 0.9451 | 0.9782 | 0.9296 | 0.9533 | 0.9434 |
| 4a_platform_holdout_TikTok | 3,224 | 1,404 | 0.8575 | 0.4937 | 0.5990 | 0.5413 | 0.7285 |
| 4a_platform_holdout_X | 2,606 | 2,022 | 0.8803 | 0.9143 | 0.8217 | 0.8656 | 0.8789 |
| 4b_teknik_holdout_angka | 4,323 | 677 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 4b_teknik_holdout_emoji | 4,303 | 697 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 4b_teknik_holdout_font_unicode | 4,257 | 743 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 4b_teknik_holdout_homoglyph | 4,280 | 720 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 4b_teknik_holdout_kapital | 4,290 | 710 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 4b_teknik_holdout_pemisah | 4,275 | 725 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 4b_teknik_holdout_polos | 4,272 | 728 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 4c_template_holdout | 3,866 | 1,134 | 0.8263 | 0.7133 | 0.9448 | 0.8129 | 0.8254 |
| 4d_train_hf_test_upload | 4,628 | 5,000 | 0.7000 | 0.6316 | 0.6000 | 0.6154 | 0.6847 |
| 4d_train_upload_test_hf | 5,000 | 4,628 | 0.7649 | 0.7799 | 0.5821 | 0.6667 | 0.7425 |

Catatan protokol: Robustness evaluation only, never used for model selection. Uses full cleaned subsets, so rows may overlap the main test set. TF-IDF fit on the training side of each scenario only.

### Tabel 8. Ukuran artefak (dari manifest)

| Berkas | Byte | Gzip byte |
| --- | --- | --- |
| model.json | 879,679 | 206,911 |
| nb_model.json | 1,260,671 | 256,973 |
| golden_tests.json | 366,535 | 73,205 |
| metrics.json | 5,852 | 1,288 |
| experiments.json | 30,803 | 3,926 |
| dataset_stats.json | 48,150 | 4,964 |
| error_analysis.json | 4,614 | 1,396 |

Total gzip rute Detector menurut manifest: 218,485 byte.
Vocab TF-IDF: 16,784 term; preprocessing P-full; seed 42.

### 4.1 Pembacaan hasil

Pada Exp 1, Linear SVM memimpin baseline (CV macro-F1 0,9802), tetapi angka
gabungan terangkat subset template (upload 0,9984) sedangkan sinyal caption
asli adalah subset HF (0,9605). Faktorial Exp 2/3 menunjukkan P-full
mengalahkan P-min pada semua model di kedua konfigurasi TF-IDF (rata-rata
+0,0045 pada T1, +0,0043 pada T2), sedangkan T2 versus T1 hanya sekitar
+0,001 — seukuran noise — sehingga dipilih T2+P-full (rata-rata macro-F1
0,9743) tanpa mengklaim keunggulan bigram yang tegas. Setelah tuning
(Exp 5), Linear SVM C=1 dengan `class_weight=balanced` terpilih dengan CV
macro-F1 0,9813 ± 0,0033 dan recall kelas 1 tertinggi pada pool seri
(0,9706).

Evaluasi test satu kali menghasilkan macro-F1 0,9864 (CI95 [0,9811, 0,9919],
PR-AUC 0,9978; TN/FP/FN/TP = 1148/4/21/753). Ranking test keenam model sama
persis dengan ranking CV, sehingga pemilihan model tidak bergantung pada
test set. Namun per sumber, macro-F1 HF adalah 0,9717 dan upload 1,0000:
seluruh 25 error model terpilih berada di subset caption asli, dengan false
negative terbanyak pada TikTok yang captionnya pendek atau hanya nama
brand. Angka gabungan karenanya tidak boleh dibaca sebagai akurasi dunia
nyata.

## 5. Generalisasi dan Limitasi

Holdout Exp 4 menunjukkan batas generalisasi yang jujur. Teknik pengaburan
yang di-holdout tetap 1,0000 pada semua rotasi karena P-full menormalkan
pengaburan dan template yang sama masih terlihat saat training. Sebaliknya,
template yang belum pernah dilihat turun ke macro-F1 0,8254, platform
TikTok yang di-holdout 0,7285, dan transfer antar-sumber hanya 0,6847
(HF→upload) serta 0,7425 (upload→HF). Artinya model menginterpolasi dengan
baik di dalam distribusi latih, tetapi melemah nyata pada pola, platform,
dan sumber yang baru.

Limitasi lain: dataset hanya mencakup caption Facebook/TikTok/X plus teks
template sintetis (Facebook/TikTok/X only); model tidak tervalidasi untuk
WhatsApp/SMS atau ragam bahasa dunia nyata yang belum terlihat (not
validated for WhatsApp/SMS); teks sangat pendek atau hanya nama brand
membawa sedikit sinyal; skor SVM adalah margin keputusan, bukan probabilitas
terkalibrasi; dan hasil prediksi bukan bukti hukum (not legal evidence)
sehingga tetap memerlukan review manusia sebelum tindakan apa pun.

## 6. Arsitektur Web dan Parity

Model terpilih diekspor ke `model.json` (vocab 16.784 term; 859 KB mentah,
202 KB gzip; total artefak rute Detector di bawah 5 MB tanpa pruning vocab)
beserta artefak metrik, eksperimen, statistik dataset, error analysis,
golden tests, dan manifest ber-SHA-256. Aplikasi React + Vite + TypeScript
memvalidasi setiap artefak dengan zod; bila artefak hilang atau tidak valid,
aplikasi menampilkan error eksplisit dan menonaktifkan prediksi tanpa
fallback. Inferensi berjalan sepenuhnya di browser dengan nol network
request saat prediksi, terverifikasi pada pengujian e2e.

Implementasi TypeScript untuk preprocessing, TF-IDF, dan classifier diuji
terhadap Python memakai 384 golden cases (362 teks held-out terstratifikasi
dan 22 edge case): label cocok 384/384, teks hasil cleaning dan token
identik, selisih skor maksimum 2,0e-15 (target ≤1e-5). Parity ini berjalan
pada `npm test` dan di CI. Fitur aplikasi meliputi detector single text
dengan penjelasan kontribusi n-gram, batch CSV hingga 5.000 baris melalui
Web Worker, preprocessing lab, dataset explorer, model comparison,
experiment lab, dashboard, dan halaman about/limitations. Semua angka di UI
dibaca dari artefak, bukan ditulis tangan.

## 7. Cara Menjalankan

Aplikasi: `npm ci`, lalu `npm run dev` (atau `npm run build` +
`npm run preview`); pengujian `npm test`, `npm run lint`, `npm run build`.
Training ulang: pipeline Python di `ml/` per stage (`combined`, `phase1`,
`exp23`, `tune`, `final`, `exp4`, `export`) atau notebook Colab
`ml/notebooks/01_run_all.ipynb`; panduan lengkap di `README.md` dan
`ml/README.md`. Stage `final` mengevaluasi test set satu kali dan tidak
boleh diulang sembarangan.

## 8. Kesimpulan

Pada dataset gabungan dan protokol ini, preprocessing P-full yang
menormalkan pengaburan ejaan memberi perbaikan konsisten, dan Linear SVM
dengan TF-IDF unigram+bigram adalah model terbaik menurut CV macro-F1
(0,9813) sekaligus test satu kali (0,9864), dengan catatan angka gabungan
terangkat subset template sintetis (HF saja 0,9717). Holdout menunjukkan
generalisasi ke template, platform, dan sumber baru masih terbatas
(0,68–0,83), sehingga JudolGuard layak sebagai alat bantu penapisan awal
dengan review manusia, bukan penentu akhir. Pekerjaan lanjutan yang masuk
akal adalah menambah caption asli berlabel dari kanal lain, memperkaya
contoh teks pendek/brand-only, dan kalibrasi probabilitas yang terdokumentasi
bila skor probabilistik dibutuhkan.

## Referensi

- Ekaputra (2026). *Indonesian Gambling Multimodal Dataset*.
  Hugging Face `0xRafie/indonesian-gambling-multimodal-dataset`, revisi
  `10483c397731af78bb4cb6ef4444bb3386c7e956`. Lisensi: metadata dataset card
  cc-by-nc-4.0; teks README CC BY 4.0 (keduanya dicantumkan, penggunaan
  akademik dengan atribusi).
- Dataset upload `JudolGuardData` (5.000 teks template sintetis, 7 teknik
  pengaburan), disediakan untuk proyek ini.
- Artefak dan laporan phase: `public/artifacts/`, `outputs/phase0/` sampai
  `outputs/phase7/`.

## Model v2 (27 Desember 2026)

Detector kini menampilkan **probabilitas promosi terkalibrasi** dalam persen
(Platt scaling dari skor out-of-fold training), dengan margin SVM tetap
ditampilkan kecil. Persen ini bukan accuracy. Model v2 dilatih dengan
augmentasi teks pendek 6.000 baris di sisi training saja (ajakan
typo/leet + brand generik acak, diseimbangkan non-promosi aktivitas biasa).
Test asli macro-F1 0,9848 (v1 0,9864, pembanding), holdout sintetis teks
pendek 0,944 (v1 0,6173). Detail: `outputs/v2/LAPORAN_V2.md`.
Rerun: `.venv/bin/python -m ml.pipeline.run --stage v2`.
