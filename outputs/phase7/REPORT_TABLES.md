# JudolGuard — Tabel Laporan (dibangkitkan dari artefak)

> Dihasilkan oleh `node scripts/report-tables.mjs` langsung dari
> `public/artifacts/*.json`. Jangan sunting angka di berkas ini;
> ubah artefaknya lewat pipeline, lalu jalankan ulang skripnya.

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

## Tabel 2. Exp 1 — Baseline enam algoritma (parameter default, P-min + TF-IDF T2, CV di train)

| Model | CV macro-F1 | CV recall (kelas 1) | HF macro-F1 | Upload macro-F1 |
| --- | --- | --- | --- | --- |
| linear_svm | 0.9802 ± 0.0029 | 0.9680 | 0.9605 | 0.9984 |
| random_forest | 0.9777 ± 0.0027 | 0.9551 | 0.9583 | 0.9956 |
| multinomial_nb | 0.9727 ± 0.0036 | 0.9486 | 0.9500 | 0.9935 |
| knn | 0.9653 ± 0.0045 | 0.9561 | 0.9333 | 0.9948 |
| xgboost | 0.9649 ± 0.0018 | 0.9244 | 0.9399 | 0.9877 |
| decision_tree | 0.9595 ± 0.0049 | 0.9412 | 0.9280 | 0.9885 |

## Tabel 3. Exp 2 + Exp 3 — Faktorial TF-IDF × preprocessing (CV di train, parameter default)

| Konfigurasi | Rata-rata macro-F1 (6 model) | Model terbaik | Macro-F1 terbaik | Rata-rata HF | Rata-rata upload |
| --- | --- | --- | --- | --- | --- |
| T1+P-min | 0.9689 | linear_svm | 0.9793 ± 0.0034 | 0.9432 | 0.9926 |
| T1+P-full | 0.9734 | linear_svm | 0.9805 ± 0.0024 | 0.9454 | 0.9992 |
| T2+P-min | 0.9701 | linear_svm | 0.9802 ± 0.0029 | 0.9450 | 0.9931 |
| T2+P-full | 0.9743 | linear_svm | 0.9811 ± 0.0028 | 0.9472 | 0.9992 |

Kesimpulan artefak: T2+P-full has the highest mean macro-F1 across models (0.9743) and best model linear_svm at 0.9811; lead over T2+P-min is 0.0042 mean / 0.0009 best.

## Tabel 4. Exp 5 — Hyperparameter tuning (T2 + P-full, CV di train)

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

## Tabel 5. Evaluasi test satu kali (n = 1,926; model tuned dilatih ulang di full train)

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

### Tabel 6. Macro-F1 test per sumber

| Model | HF (caption asli) | Upload (template pengaburan) |
| --- | --- | --- |
| linear_svm | 0.9717 | 1.0000 |
| random_forest | 0.9648 | 1.0000 |
| multinomial_nb | 0.9627 | 1.0000 |
| xgboost | 0.9499 | 1.0000 |
| decision_tree | 0.9395 | 0.9958 |
| knn | 0.9268 | 1.0000 |

## Tabel 7. Exp 4 — Holdout generalisasi (model terpilih; evaluasi robustness, bukan untuk pemilihan model)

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

## Tabel 8. Ukuran artefak (dari manifest)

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
