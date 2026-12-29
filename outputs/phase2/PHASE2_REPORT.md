# JudolGuard — Phase 2 Selesai: Eksperimen, Tuning, Final, Holdout

Tanggal: 25 Desember 2026  
Task selesai: ML-10 Exp2, ML-11 Exp3, ML-12 Exp5 tuning, ML-13 final test, ML-14 Exp4 holdout, ML-15 runtime notes, ML-16 Colab runner  
Kode: `ml/pipeline/phase2.py` (stage `exp23`, `tune`, `final`, `exp4`, `all`; bisa resume per tahap)  
Environment: Python 3.12.3, scikit-learn 1.10.0, XGBoost 3.5.0, pandas 3.1.2, seed 42 di semua tahap.

Protokol yang dijaga: split Phase 1 tidak diubah (train 7.702 / test 1.926), test hanya dievaluasi satu kali di ML-13, hanya `text` yang jadi fitur, TF-IDF selalu fit di fold/sisi train saja.

## ML-10 + ML-11 — Faktorial TF-IDF × preprocessing (CV di train)

Enam algoritma parameter default, StratifiedKFold(5, shuffle, seed 42). Kombinasi T2+P-min memakai ulang angka `outputs/phase1/baseline_cv.json` karena fold, seed, dan datanya identik; tiga kombinasi lain dihitung baru.

| Kombinasi | Rata-rata macro-F1 6 model | Model terbaik | Rata-rata HF | Rata-rata upload |
|---|---:|---|---:|---:|
| T1+P-min | 0,9689 | Linear SVM 0,9793 | 0,9432 | 0,9926 |
| T1+P-full | 0,9734 | Linear SVM 0,9805 | 0,9454 | 0,9992 |
| T2+P-min | 0,9701 | Linear SVM 0,9802 | 0,9450 | 0,9931 |
| T2+P-full | 0,9743 | Linear SVM 0,9811 | 0,9472 | 0,9992 |

Macro-F1 per model per kombinasi:

| Model | T1+P-min | T1+P-full | T2+P-min | T2+P-full |
|---|---:|---:|---:|---:|
| KNN | 0,9657 | 0,9684 | 0,9653 | 0,9679 |
| Decision Tree | 0,9581 | 0,9658 | 0,9595 | 0,9690 |
| Random Forest | 0,9766 | 0,9785 | 0,9777 | 0,9802 |
| XGBoost | 0,9646 | 0,9711 | 0,9649 | 0,9722 |
| Multinomial NB | 0,9691 | 0,9761 | 0,9727 | 0,9755 |
| Linear SVM | 0,9793 | 0,9805 | 0,9802 | 0,9811 |

**Kesimpulan Exp3 (preprocessing):** P-full mengalahkan P-min di **semua** model pada kedua TF-IDF, selisih rata-rata +0,0045 (T1) dan +0,0043 (T2). Ini di atas noise fold (std ±0,001–0,005) dan konsisten arahnya, jadi gain-nya nyata, bukan kebetulan satu model. Kenaikan terbesar di subset upload (rata-rata 0,9931 → 0,9992 di T2) karena normalisasi homoglyph/leet/pemisah/font-unicode memang menargetkan teknik pengaburan di sana; subset HF ikut naik tipis (0,9450 → 0,9472), jadi P-full tidak merusak caption asli.

**Kesimpulan Exp2 (TF-IDF):** T2 (uni+bigram) di atas T1 hanya +0,0011 (P-min) dan +0,0009 (P-full) rata-rata, dengan KNN justru sedikit turun. Selisih ini seukuran noise fold, jadi klaim yang jujur: bigram membantu tipis dan tidak merugikan, bukan kemenangan besar.

**Kombinasi terpilih untuk tuning/final: T2+P-full** — rata-rata macro-F1 tertinggi (0,9743) dan model terbaik tertinggi (Linear SVM 0,9811).

## ML-12 — Exp5 tuning (CV di train, kombinasi T2+P-full)

Grid persis plan §6. Search `n_jobs=2`, model internal `n_jobs=1` demi memori.

| Model | Kandidat | Parameter terbaik | CV macro-F1 | ±std | CV recall | Waktu tuning |
|---|---:|---|---:|---:|---:|---:|
| Linear SVM | 14 | C=1, class_weight=balanced | 0,9813 | 0,0033 | 0,9706 | 30 dtk |
| Random Forest | 15 | n_estimators=200, min_samples_split=5, max_features=sqrt, max_depth=None | 0,9803 | 0,0010 | 0,9609 | 238 dtk |
| Multinomial NB | 10 | alpha=0.01, fit_prior=False | 0,9774 | 0,0023 | 0,9612 | 20 dtk |
| XGBoost | 20 | subsample=1.0, n_estimators=200, max_depth=8, learning_rate=0.2, colsample_bytree=0.6 | 0,9732 | 0,0014 | 0,9473 | 1106 dtk |
| Decision Tree | 72 | criterion=gini, max_depth=40, min_samples_leaf=1, min_samples_split=5 | 0,9711 | 0,0049 | 0,9493 | 348 dtk |
| KNN | 10 | weights=distance, n_neighbors=15 | 0,9703 | 0,0046 | 0,9522 | 35 dtk |

**Pemilihan model (aturan plan §7):**
- Step 1 highest CV macro-F1: linear_svm 0.9813 +/- 0.0033.
- Step 2 tie pool (within 0.5pt or one std of best): linear_svm (0.9813, recall 0.9706), random_forest (0.9803, recall 0.9609), multinomial_nb (0.9774, recall 0.9612).
- Step 2 tie-break by CV recall class 1: linear_svm recall 0.9706.
- Step 4 deployability (D-005): linear_svm exports trivially to JSON (linear/NB weights).

Model terpilih: **Linear SVM, C=1, class_weight=balanced**, CV macro-F1 0,9813 ± 0,0033, recall 0,9706. Random Forest dekat (0,9803) tapi artefaknya ±59 MB dan tidak trivial diekspor; SVM ±0,8 MB, prediksi ±0,05 ms/teks, dan bobot linearnya langsung bisa jadi JSON untuk browser di Phase 3.

## ML-13 — Evaluasi final di test set (satu kali, n=1.926)

Enam model tuned dilatih ulang di full train, lalu test dievaluasi satu kali. CI dari bootstrap 1.000 resample prediksi test, seed 42.

| Model | Accuracy | Precision | Recall | F1 | Macro-F1 | CI 95% macro-F1 | PR-AUC | HF macro-F1 | Upload macro-F1 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| Linear SVM | 0,9870 | 0,9947 | 0,9729 | 0,9837 | **0,9864** | [0,9811, 0,9919] | 0,9978 | 0,9717 | 1,0000 |
| Random Forest | 0,9839 | 0,9987 | 0,9612 | 0,9796 | **0,9832** | [0,9772, 0,9892] | 0,9968 | 0,9648 | 1,0000 |
| Multinomial NB | 0,9829 | 0,9894 | 0,9677 | 0,9784 | **0,9821** | [0,9761, 0,9881] | 0,9981 | 0,9627 | 1,0000 |
| XGBoost | 0,9772 | 0,9932 | 0,9496 | 0,9709 | **0,9761** | [0,9690, 0,9828] | 0,9957 | 0,9499 | 1,0000 |
| Decision Tree | 0,9704 | 0,9851 | 0,9406 | 0,9623 | **0,9690** | [0,9608, 0,9771] | 0,9529 | 0,9395 | 0,9958 |
| KNN | 0,9668 | 0,9837 | 0,9328 | 0,9576 | **0,9651** | [0,9564, 0,9734] | 0,9955 | 0,9268 | 1,0000 |

Urutan test **sama persis** dengan urutan CV tuning (Linear SVM > Random Forest > Multinomial NB > XGBoost > Decision Tree > KNN), jadi tidak ada kejutan ranking yang harus dijelaskan. Linear SVM: TN 1148, FP 4, FN 21, TP 753. Semua kesalahan SVM ada di subset HF (FP 4, FN 21); subset upload test 1.000 baris dijawab sempurna oleh SVM/RF/NB/XGB/KNN. Angka gabungan 0,9864 karena itu harus selalu dibaca bersama angka HF-nya, 0,9717.

**Error analysis (Linear SVM):** FN terbanyak dari TikTok (12 dari 21), umumnya caption sangat pendek, hanya nama brand/hashtag, atau promosi yang menyamar sebagai konten biasa; FP hanya 4, termasuk teks anti-judol yang menyebut kata judol untuk menolaknya. Detail 10 FP + 10 FN teratas (URL/mention dimasking) ada di `error_analysis.json`.

## ML-14 — Exp4 holdout generalisasi (model terpilih)

Evaluasi robustness terpisah, **bukan** untuk pemilihan model. Memakai subset clean penuh, jadi barisnya boleh tumpang tindih main test. TF-IDF fit sisi train tiap skenario saja.

| Skenario | n train | n test | Precision | Recall | F1 | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| 4a Platform: tahan Facebook | 3426 | 1202 | 0,9782 | 0,9296 | 0,9533 | **0,9434** |
| 4a Platform: tahan TikTok | 3224 | 1404 | 0,4937 | 0,5990 | 0,5413 | **0,7285** |
| 4a Platform: tahan X | 2606 | 2022 | 0,9143 | 0,8217 | 0,8656 | **0,8789** |
| 4b Teknik: tahan angka | 4323 | 677 | 1,0000 | 1,0000 | 1,0000 | **1,0000** |
| 4b Teknik: tahan emoji | 4303 | 697 | 1,0000 | 1,0000 | 1,0000 | **1,0000** |
| 4b Teknik: tahan font_unicode | 4257 | 743 | 1,0000 | 1,0000 | 1,0000 | **1,0000** |
| 4b Teknik: tahan homoglyph | 4280 | 720 | 1,0000 | 1,0000 | 1,0000 | **1,0000** |
| 4b Teknik: tahan kapital | 4290 | 710 | 1,0000 | 1,0000 | 1,0000 | **1,0000** |
| 4b Teknik: tahan pemisah | 4275 | 725 | 1,0000 | 1,0000 | 1,0000 | **1,0000** |
| 4b Teknik: tahan polos | 4272 | 728 | 1,0000 | 1,0000 | 1,0000 | **1,0000** |
| 4c Template holdout (9 template) | 3866 | 1134 | 0,7133 | 0,9448 | 0,8129 | **0,8254** |
| 4d Latih HF → uji upload | 4628 | 5000 | 0,6316 | 0,6000 | 0,6154 | **0,6847** |
| 4d Latih upload → uji HF | 5000 | 4628 | 0,7799 | 0,5821 | 0,6667 | **0,7425** |

Template yang ditahan di 4c: J01, J07, J11, J12, N02, N04, N12, N13, N23 (4 dari 18 template judol, 5 dari 24 template non-judol, seed 42).

**Cara membaca Exp4 dengan jujur:**
- **4b teknik = 1,0000 di semua rotasi.** Bukan karena modelnya sakti, tapi karena P-full menormalkan semua teknik pengaburan kembali ke bentuk polos dan template-nya tetap sama. Teknik pengaburan bukan lagi tantangan setelah normalisasi; yang belum teruji adalah kata-kata baru.
- **4c template = 0,8254.** Begitu frasa templatenya belum pernah dilihat, macro-F1 jatuh ±0,17 dari angka test upload. Ini bukti langsung bahwa angka upload di test utama terangkat hafalan template. Recall tetap tinggi (0,9448), yang jatuh precision (0,7133): model cenderung menuduh teks non-judol berfrasa asing sebagai promosi.
- **4a platform tidak rata:** Facebook 0,9434, X 0,8789, TikTok 0,7285. TikTok paling sulit karena distribusi labelnya miring (mayoritas non-judol) dan caption promosinya pendek/berbeda gaya; precision-nya hanya 0,4937 saat platform itu tidak ada di training.
- **4d transfer antar-sumber paling rendah:** latih HF → uji upload 0,6847; latih upload → uji HF 0,7425. Model yang hanya belajar satu sumber tidak otomatis paham sumber lain. Ini alasan dataset gabungan memang perlu, sekaligus batas klaim: hasil utama berlaku untuk campuran dua sumber ini, bukan jaminan untuk teks judol di luar keduanya.

## Kesimpulan Phase 2

1. Preprocessing P-full terbukti membantu secara konsisten (+0,004 macro-F1 rata-rata, semua model naik); TF-IDF bigram membantu tipis dalam noise.
2. Setelah tuning, Linear SVM (C=1, balanced) terpilih lewat aturan resmi: CV macro-F1 tertinggi 0,9813, recall tie-break tertinggi, artefak kecil, dan trivial diekspor ke JSON.
3. Di test set satu kali evaluasi: macro-F1 0,9864 [0,9811, 0,9919], dengan HF 0,9717 dan upload 1,0000. Ranking test sama dengan ranking CV.
4. Holdout menunjukkan batas sebenarnya: teknik pengaburan sudah tertangani normalisasi (1,0000), tetapi frasa/template baru (0,8254), platform TikTok (0,7285), dan transfer antar-sumber (0,6847–0,7425) jauh lebih sulit. Klaim laporan dan UI harus menyebut batas ini.

Artefak: `exp23.json`, `exp5.json`, `selection.json`, `metrics.json`, `error_analysis.json`, `exp4.json`, `runtime_notes.md` di folder ini. Berikutnya Phase 3: export model Linear SVM + TF-IDF + preprocessing P-full ke JSON dan parity test Python↔TypeScript.
