# Data tambahan JudolGuard v4.2

`training_additions.csv` berisi 4.000 teks dengan kolom `text`, `label`,
`source` dan `family`. Label 1 berarti promosi judi online. Label 0
berarti non-promosi.

| Sumber | Jumlah | Promosi | Non-promosi |
|---|---:|---:|---:|
| Komentar YouTube dari Kaggle | 1.200 | 32 | 1.168 |
| Komentar dan ulasan SmSA | 800 | 0 | 800 |
| Contoh sintetis | 2.000 | 1.600 | 400 |
| Total | 4.000 | 1.632 | 2.368 |

- Komentar YouTube berasal dari satu siaran langsung Wayang Jogja Night
  Carnival 2024. Label promosi bersumber dari dataset, tanpa audit manual
  menyeluruh. Kolom penulis dan waktu dihapus. Baris duplikat disaring
  berdasarkan teks yang dilihat model. Sumber `yaemico/deteksi-judi-online`
  v1, CC BY 4.0. [Dataset Kaggle](https://www.kaggle.com/datasets/yaemico/deteksi-judi-online)
- Komentar dan ulasan SmSA diambil dari Parquet train yang ada di repo.
  Label sentimen diganti dengan label non-promosi untuk tahap ini.
  SmSA dikreditkan kepada Ayu Purwarianti dan Ida Ayu Putu Ari Crisdayanti
  serta IndoNLU, CC BY-SA 4.0. Bagian SmSA dalam CSV menggunakan lisensi
  yang sama. [Dataset SmSA](https://huggingface.co/datasets/SEACrowd/smsa)
- Contoh sintetis mencakup tautan `.example`, nama situs fiktif, kode
  pendek, emoji, leetspeak dan pemisah karakter. Contoh non-promosi memakai
  format serupa. Empat contoh singkatan atau slang tanpa konteks
  (`gacor`, `jp`, `wd`, `rtp`) diberi label non-promosi dalam data latih.
  Dua kalimat uji pengguna tentang sholat dan makan tetap disisihkan.

Latih ulang dari CSV dengan `python -m ml.pipeline.run --stage v4.2`.
Untuk membuat CSV dari sumbernya, unduh ZIP dataset Kaggle v1, pasang
`pyarrow`, lalu jalankan
`python -m ml.pipeline.augment_v4_2 --youtube-zip PATH_KE_ZIP`.

`evaluation.json` mencatat hasil per set, perbandingan dengan v4.1 dan
kandidat yang dipertimbangkan. `challenge_results.csv` mencatat prediksi
untuk contoh tantangan karangan yang disisihkan dari data latih. Skor
set tantangan dipakai untuk memilih kandidat.

| Evaluasi | Macro-F1 v4.1 | Macro-F1 v4.2 |
|---|---:|---:|
| Tantangan internal teks pendek, tautan, emoji, simbol, dan teks panjang | 0,8999 | 1,0000 |
| Holdout komentar berlabel manusia | 0,9233 | 0,9316 |
| Split asli sebagai pembanding | 0,9848 | 0,9837 |
| Holdout sintetis v2 | 0,9161 | 0,9042 |
| Holdout sintetis v3 | 0,9925 | 0,9744 |
