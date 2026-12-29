# JudolGuard — Runtime Notes (ML-15)

Diukur 25 Desember 2026 di mesin lokal (4 core, RAM ±7,8 GB, CPU saja).
Environment: Python 3.12.3, scikit-learn 1.10.0, XGBoost 3.5.0, pandas 3.1.2, numpy 2.5.5.
Paralelisme dibatasi demi memori: search tuning `n_jobs=2` dengan model internal `n_jobs=1`; pipeline lain internal `n_jobs<=2`. Di Colab free tier (2 core) perkirakan 1,5–2x lebih lama untuk tahap tuning.

## Waktu per tahap Phase 2

| Tahap | Wall time | Catatan |
|---|---:|---|
| exp23 (Exp2+Exp3 faktorial) | 145 dtk | 3 kombinasi dihitung baru, T2+P-min reuse baseline |
| tune (Exp5) | 1779 dtk | didominasi XGBoost + Decision Tree grid |
| final (ML-13) | 27 dtk | 6 model retrain + test + bootstrap CI |
| exp4 (holdout) | 10 dtk | 13 skenario, model Linear SVM |

## Waktu tuning per model

| Model | Kandidat | Fit rata-rata/fold | Total tuning |
|---|---:|---:|---:|
| Linear SVM | 14 | 0.63 dtk | 30 dtk |
| Random Forest | 15 | 7.40 dtk | 238 dtk |
| Multinomial NB | 10 | 0.60 dtk | 20 dtk |
| XGBoost | 20 | 16.10 dtk | 1106 dtk |
| Decision Tree | 72 | 1.84 dtk | 348 dtk |
| KNN | 10 | 0.63 dtk | 35 dtk |

## Train + prediksi model final (full train 7.702, test 1.926)

| Model | Train | Prediksi per teks | Ukuran artefak pickle* |
|---|---:|---:|---:|
| Linear SVM | 0.55 dtk | 0.041 ms | 0.82 MB |
| Random Forest | 5.12 dtk | 0.143 ms | 59.18 MB |
| Multinomial NB | 0.56 dtk | 0.040 ms | 1.22 MB |
| XGBoost | 14.44 dtk | 0.047 ms | 0.97 MB |
| Decision Tree | 1.07 dtk | 0.039 ms | 0.84 MB |
| KNN | 0.59 dtk | 0.436 ms | 3.08 MB |

*Ukuran pickle pipeline (TF-IDF + model) dari tahap tuning, untuk tie-break pemilihan; artefak JSON browser di Phase 3 akan berbeda ukuran.

Catatan: XGBoost adalah bottleneck di semua tahap (fit ±16 dtk/fold saat tuning, train final ±14 dtk). Random Forest artefaknya jauh terbesar (±59 MB). Linear SVM terpilih juga yang tercepat dilatih di antara model teratas dan prediksi ±0,04 ms/teks di Python; angka browser diukur di Phase 3/7.
