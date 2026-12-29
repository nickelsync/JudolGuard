# Audit Dataset Publik 2026 — JudolGuard v4 (data prep, 29 Des 2026)

Syarat pengguna: data real terbaru dari 2026. Pencarian dilakukan di
Hugging Face, Kaggle, dan GitHub. Training v4 **belum** dijalankan;
artefak model v3 tidak diubah. File unduhan ada di `data/raw_v4/`.

## Yang berhasil diunduh sah (lisensi jelas, terbit/diperbarui 2026)

| Dataset | Lisensi | Terbit/update | Isi audit |
|---|---|---|---|
| Kaggle `ahmadigardi/dataset-judol-youtube-10000` | CC0 | 2026-11-15 | 10.000 baris, seimbang spam 5.000 / bukan_spam 5.000, unik 10.000, overlap data lama 0, overlap test asli 0. **Caveat:** 4.005 baris adversarial (leet/pemisah/homoglyph) dan kategori rapi — tampak sintetis/terkurasi, bukan komentar mentah; tidak ada tanggal komentar, jadi "2026" hanya tanggal terbit dataset. |
| Kaggle `kyyyy8/dataset-komentar-judi-online-di-youtube` | Apache-2.0 | 2026-02-24 | 45.592 baris, label 0: 33.899 / 1: 11.693. Hanya 34.298 teks unik (11.000 duplikat), 1 grup konflik label, overlap data lama 15 baris, overlap test 0. Tanpa tanggal; asal-usul komentar tidak didokumentasikan. |
| Kaggle `alexandrokalindra/dataset-scraping-komentar-judi-online` | CC BY 4.0 | 2026-05-12 | Komentar YouTube real: `df_final.csv` 20.000 baris (genre gaming/sport), komentar 2025-09-20 s.d. 2026-04-14, 16.502 komentar bertanggal 2026. **Caveat besar:** label massal di `annotated_datasets/` 18.637 dari 18.687 adalah `auto_label` dari ensemble model pretrained (IndoBERT dll.) — memakai label itu untuk training berarti distilasi classifier pretrained, melanggar semangat aturan proyek. Yang aman: `manually_annotated_dataset.csv` 967 baris berlabel manusia (Normal 490 / Judol 477, 1 anotator, komentar 2025-05-26 s.d. 2026-03-19), dan `df_final.csv` tanpa label sebagai kandidat pelabelan manual. Kolom `author` ada di file mentah — wajib dibuang sebelum dipakai/disimpan ulang. |
| Kaggle `nazwanazwa/judol-komentar` | CC0 | 2026-04-22 | 6.350 baris xlsx, label 1: 3.187 / 0: 3.161, hanya 2.696 teks unik, overlap data lama 2, overlap test 0. **Caveat:** tanggal komentar di file adalah 2024-10-08 (serial Excel 45572), jadi bukan komentar 2026 meski dataset terbit 2026; ada kolom nama akun yang wajib dibuang. |

Dedup dihitung pada teks ternormalisasi (NFKC + casefold + rapikan spasi)
terhadap `outputs/phase0/cleaned_dataset.csv` (9.628 baris) dan subset
test asli 1.926 baris. Semua kandidat di atas overlap test = 0.

## Yang tidak bisa dipakai + alasan jujur

- **HF `MuhammadLuthfi14/KomdigiPNP-PJOclassification-Dataset`** (16.650
  komentar YouTube/IG/TikTok/Facebook, terbit 2026-12-23): diverifikasi
  ulang 29 Des 2026, API dan file README mengembalikan **401** —
  private/gated. Tidak diakali; perlu akses dari pemiliknya.
- **HF `yorris/kumpulan_url_judol_dan_non_judol`** (2026-05-25): repo
  kosong, hanya `.gitattributes`, tanpa lisensi.
- **GitHub `davinzlopez/dataset_judol`** (2026-05-15),
  **`ZeroCraft12/Dataset-Komentar-YouTube-Obfuskasi-Judi-Online`**
  (2026-11-23), **`wahyu0051601/online-gambling-comment-classification`**
  (2026-11-28, 10.230 komentar YouTube): publik dan bisa diunduh, tetapi
  **tanpa lisensi**; yang terakhir bahkan memuat nama akun mentah dengan
  peringatan redistribusi di README-nya. Tidak diunduh untuk training.
- **Kaggle `alexandrokalindra/spam-judol-dataset`** (2026-06-22) dan
  `risqinaazhary/sentimen-judi-online-di-x-1508-teks` (2026-11-01):
  lisensi Unknown.
- HF `0xRafie/indonesian-gambling-multimodal-dataset` (CC BY-NC 4.0,
  update 2026-11-19) sudah menjadi sumber data lama, bukan data baru.

## Rekomendasi pemakaian v4

1. Sumber real 2026 terkuat: komentar YouTube API resmi yang dikumpulkan
   sendiri (`ml/pipeline/collect_youtube.py`) + pelabelan manual.
2. Tambahan sah: subset manual 967 baris alexandrokalindra (CC BY 4.0,
   atribusi) dan `df_final.csv` 2026 sebagai kandidat label manual
   (buang kolom author).
3. `kyyyy8` (Apache-2.0) boleh dipakai setelah dedup 45.592 → 34.298 dan
   membuang 15 baris overlap; sadari tanggal komentar tidak terbukti 2026.
4. `ahmadigardi` (CC0) perlakukan sebagai augmentasi sintetis, bukan
   bukti komentar real.
5. `nazwanazwa` jangan diklaim data 2026 (komentar 2024).
