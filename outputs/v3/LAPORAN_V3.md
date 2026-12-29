# Laporan Model v3 JudolGuard (29 Desember 2026)

## Pemicu

Penguji menemukan false positive: teks **"solat 5 waktu pahala pasti gacor"**
terdeteksi promosi **87,7%** oleh model v2. Pengguna meminta dataset
diperbarui dan training ulang dengan data lebih banyak dan bervariasi,
kalau bisa dari komentar real. Contoh persis ini dan contoh leet lama
**tidak** dimasukkan ke training (di-assert di kode); keduanya harus
ditangani oleh pola.

## Diagnosis v2

Preprocessing P-full tidak mengubah teks. Token: `solat, waktu, pahala,
pasti, gacor` (angka 5 dibuang token pattern). Kontribusi di model v2:

| term | kontribusi | koefisien |
|---|---|---|
| gacor | +0,7475 | +2,2037 |
| pasti | +0,1192 | +0,1989 |
| waktu | −0,2605 | −0,3593 |
| intercept | −0,2627 | |

`solat` dan `pahala` **OOV** (tidak ada di vocabulary), jadi konteks
religius tidak punya suara; kata pemicu ambigu `gacor` mendominasi.
Skor +0,3435 → probabilitas terkalibrasi 87,7%.

## Data baru

### Real: SmSA (komentar/review Indonesia)

- Sumber: SmSA (Purwarianti & Crisdayanti 2019), komentar dan review
  Indonesia dari berbagai platform, asal lisensi **CC BY-SA 4.0**;
  diunduh lewat mirror HF `kornwtp/smsa-ind-classification`
  (kartu lisensi MIT, merujuk IndoNLU). Atribusi wajib.
- Dipakai sebagai **negatif umum** (label sentimen dibuang): 3.000 baris
  train (teks ≤220 karakter, sampel deterministik seed 42) + 819 baris
  validasi untuk mengukur false positive rate pada komentar real.
- Dedup normalized terhadap seluruh dataset lama dan test asli: overlap 0.
- Dataset judol real lain yang ditemukan di Hugging Face
  (`indirapravianti/online_gambling_yt_comments`,
  `treamyracle/dataset-judol-finetune`, `yaemico/deteksi-judi-online`,
  `hanzceo/JOSS-data-L3`) **tidak dipakai**: tidak ada lisensi jelas
  dan/atau tidak dapat diakses publik. Tidak ada scraping platform.

### Sintetis v3: 12.000 baris training-side (seimbang 6.000/6.000)

- Hard negative: konteks ibadah (solat/ngaji/dzikir/puasa/sedekah),
  keseharian, sekolah, kerja, bisnis legit (bonus/gratis ongkir/hadiah
  pelanggan), game non-judi, olahraga, metafora jackpot, dan teks
  anti-judol/edukasi — semuanya memuat kata pemicu ambigu (gacor, hoki,
  cuan, pasti, menang, bonus, gratis, hadiah) tanpa promosi judi.
- Hard positive: ajakan halus, testimoni palsu, iming-iming, variasi
  typo/leet/separator/homoglyph/emoji/kapital, brand generik acak
  (suku kata + digit, tanpa daftar situs nyata).
- Holdout v3 terpisah 1.600 baris: keluarga frasa, seed, dan pool suku
  kata berbeda, termasuk hard negative religius/keseharian.

Total training v3: **28.702 baris** (asli 7.702 + augmentasi v2 6.000 +
augmentasi v3 12.000 + SmSA real 3.000), label 0 = 16.607, label 1 = 12.095.

## Protokol dan seleksi

Kandidat dibandingkan dengan CV 5-fold di training v3 + holdout:
word TF-IDF uni+bigram C ∈ {0,5; 1; 2}, bobot augmentasi ∈ {0,5; 1; 2},
dan word+char_wb. Guard: test asli tidak turun >0,003 dari v2, contoh
leet terdeteksi, contoh religius non-promosi. Terpilih **word TF-IDF
uni+bigram, Linear SVM C=0,5, class_weight balanced, bobot augmentasi 1**
(CV macro-F1 0,9938; vocabulary 28.637). Char_wb kembali kalah di holdout
dan menggandakan vocabulary. Threshold tetap 0. Kalibrasi Platt ulang
dari skor out-of-fold (a=6,789, b=0,0124); persen = probabilitas promosi
terkalibrasi, bukan akurasi.

## Hasil v2 vs v3

| Evaluasi | v2 | v3 |
|---|---|---|
| Test asli macro-F1 (n=1.926, komparator) | 0,9848 | **0,9854** |
| Test asli per sumber HF / upload | 0,9684 / 1,0000 | 0,9695 / 1,0000 |
| Confusion test (TN/FP/FN/TP) | 1146/6/22/752 | 1147/5/22/752 |
| Holdout sintetis v2 macro-F1 (n=1.200) | 0,9440 | 0,9058 |
| Holdout hard-negative v3 macro-F1 (n=1.600) | 0,9480 | **0,9819** |
| FPR komentar real SmSA validasi (n=819) | 1,34% | **0,00%** |
| "solat 5 waktu pahala pasti gacor" | +0,3435 / 87,7% promosi | **−0,5816 / 1,9% non-promosi** |
| "4YO M4IN D! MKDIR999" | +0,9859 / 99,7% promosi | **+1,0003 / 99,9% promosi** |
| Kalibrasi Brier/ECE test asli | 0,0115 / 0,0103 | 0,0123 / 0,0091 |

Trade-off jujur: holdout sintetis v2 turun 0,9440 → 0,9058. Distribusi
training bergeser ke konteks legit ber-kata-pemicu, sehingga sebagian
ajakan pendek ambigu v2 kini lebih hati-hati dinilai. Test asli justru
naik tipis dan false positive pada komentar real hilang di validasi SmSA.

## Artefak dan verifikasi

- `model.json` v3 vocabulary 28.637; total artefak Detector 427.553 B gz
  (naik dari 239.907 B gz di v2, masih jauh di bawah budget 5 MB).
- Golden parity diregenerasi: label match 384/384 Python↔TypeScript.
- `npm test` 40/40, lint/tsc/build bersih.
- Screenshot detector desktop 1280 + mobile 360 dengan contoh religius:
  1,9% non-promosi, overflow 0, console bersih
  (`outputs/v3/screenshots/`).

## Limitasi

- Augmentasi v3 dan holdout-nya sintetis buatan sendiri; angka holdout
  v3 adalah bukti generalisasi pola dalam keluarga yang kami rancang,
  bukan bukti dunia nyata. Satu-satunya sinyal real baru adalah FPR
  SmSA (negatif saja; tidak mengukur recall promosi real).
- SmSA adalah komentar/review umum, bukan komentar promosi; tidak ada
  dataset promosi judol real berlisensi jelas yang bisa ditambahkan.
- Test asli sudah pernah dilihat sejak v1; posisinya komparator.
- Kata pemicu tunggal tanpa konteks tetap ambigu secara inheren;
  model menilai konteks, bukan menghafal kata.
