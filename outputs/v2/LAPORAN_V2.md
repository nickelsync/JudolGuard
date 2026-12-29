# JudolGuard Model v2 — Augmentasi Teks Pendek + Probabilitas Terkalibrasi

Dikerjakan 27 Desember 2026 atas permintaan pengguna setelah contoh
`4YO M4IN D! MKDIR999` terklasifikasi non-promotion oleh v1. Contoh itu dan
token brand-nya **tidak** dimasukkan ke data training; ia harus tertangkap
karena pola, bukan hafalan. Zip `judolguard_full-project_phase0-7.zip`
**superseded** oleh `judolguard_full-project_v2.zip`.

## Protokol

- Augmentasi hanya di sisi training. Test asli (1.926 baris) dipakai ulang
  sebagai pembanding v1 vs v2, **bukan** evaluasi buta pertama.
- Holdout sintetis baru 1.200 baris (600/600) dengan keluarga frasa, seed,
  dan pool suku kata brand berbeda dari augmentasi training.
- Pemilihan fitur dari CV 5-fold di training teraugmentasi + holdout
  sintetis, dengan guard macro-F1 test asli tidak turun >0,002 dari v1 dan
  contoh pengguna terdeteksi.
- Kalibrasi Platt dilatih dari skor out-of-fold training teraugmentasi,
  bukan dari test. Persen di UI adalah **probabilitas promosi
  terkalibrasi**, bukan accuracy (accuracy adalah metrik level dataset).

## Augmentasi

Generator `ml/pipeline/augment_v2.py`, seed training 20261227,
seed holdout 777001. Ditambahkan **6,000
baris** (3.000 promosi + 3.000 non-promosi) ke 7.702 baris training asli
(total 13,702). Promosi: ajakan pendek variasi
typo/leet/separator/homoglyph/kapital/emoji + token brand generik acak
(suku kata acak + 2–4 digit, dibuat per baris; bukan nama situs judi asli,
bukan daftar brand). Non-promosi penyeimbang memakai pola permukaan sama
untuk aktivitas biasa (futsal, belajar, aplikasi legit, event) supaya model
tidak belajar "ayo main = promosi" atau "token berangka = promosi".
Dedup terhadap test asli dan contoh pengguna diverifikasi di kode.
Data: `outputs/v2/augmentation_train.csv`,
`outputs/v2/synthetic_holdout.csv`, log `outputs/v2/augmentation_log.json`.

Contoh augmentasi promosi: `daftar kimi6931 jp b.e.s.a.r`; `berri6032 lagi gacor sekarang juga`; `cobain main gaka108`; `COBAIN NOLO9953 SCATTER HITAM`.
Contoh non-promosi: `sinni mainnn tenis meja besok paig`; `c3pat m41n 8admint0n d1 p3rpus74k44n`; `sini masak bareng pakai aplikasi saan763`; `BURUAN FUTSAL PAKAI APLIKASI DANO555`.

## Perbandingan fitur

| Fitur | C | bobot char | CV macro-F1 | Holdout sintetis | Test asli | Vocab |
|---|---:|---:|---:|---:|---:|---:|
| word | 0.5 | - | 0.9875 ±0.0028 | 0.9415 | 0.9848 | 18,594 |
| word | 1.0 | - | 0.9878 ±0.0031 | 0.9440 | 0.9848 | 18,594 |
| word | 2.0 | - | 0.9871 ±0.0027 | 0.9432 | 0.9854 | 18,594 |
| word+char | 0.5 | 0.5 | 0.9905 ±0.0028 | 0.9101 | 0.9864 | 38,594 |
| word+char | 1.0 | 0.5 | 0.9904 ±0.0028 | 0.9050 | 0.9870 | 38,594 |
| word+char | 2.0 | 0.5 | 0.9901 ±0.0027 | 0.9033 | 0.9875 | 38,594 |
| word+char | 0.5 | 1.0 | 0.9915 ±0.0026 | 0.8930 | 0.9859 | 38,594 |
| word+char | 1.0 | 1.0 | 0.9909 ±0.0024 | 0.8938 | 0.9870 | 38,594 |
| word+char | 2.0 | 1.0 | 0.9908 ±0.0019 | 0.8913 | 0.9875 | 38,594 |

Terpilih: **word TF-IDF T2 saja, C=1** (CV 0.9878).
Char_wb (3–5) menaikkan CV dan test asli sedikit, tetapi menurunkan holdout
sintetis cukup besar (0,89–0,91 vs 0,944) — pola karakter brand training
tidak generalisasi ke brand holdout — dan menggandakan vocab. Ambang
keputusan tetap 0, tidak diturunkan.

## Hasil v1 vs v2

| Model | Test acc | Test macro-F1 | Test precision | Test recall | Holdout macro-F1 | Holdout recall | Skor contoh pengguna |
|---|---:|---:|---:|---:|---:|---:|---:|
| v1 | 0.9870 | 0.9864 | 0.9947 | 0.9729 | 0.6173 | 0.3283 | -0.2196 |
| v2 | 0.9855 | 0.9848 | 0.9921 | 0.9716 | 0.9440 | 0.8900 | +0.9859 |

Per-source test macro-F1: v1 HF 0.9717 /
upload 1.0000; v2 HF
0.9684 / upload
1.0000.
Confusion test v2: {'tn': 1146, 'fp': 6, 'fn': 22, 'tp': 752} (v1:
{'tn': 1148, 'fp': 4, 'fn': 21, 'tp': 753}). Jadi ada trade-off jujur:
v2 kehilangan 0,0016 macro-F1 di test asli (3 error tambahan) tetapi recall
teks pendek sintetis naik dari 0.3283 ke
0.8900. Contoh pengguna kini promosi
dengan skor +0.9859 dan probabilitas
terkalibrasi 99.7%.

## Kalibrasi

Platt sigmoid `p = sigmoid(5.8685 * skor -0.0509)`.

| Set | Brier | Log loss | ECE (10 bin) |
|---|---:|---:|---:|
| OOF training teraugmentasi | 0.0097 | 0.0378 | 0.0024 |
| Test asli | 0.0115 | 0.0457 | 0.0103 |
| Holdout sintetis | 0.0393 | 0.1206 | 0.0639 |

ECE holdout lebih besar karena sebagian promosi pendek keluarga frasa baru
mendapat probabilitas rendah-menengah; persen adalah estimasi, bukan janji.

## Artefak dan UI

`model.json` v2 vocab 18,594,
966,850 B raw /
226,278 B gz; total artefak
Detector 239,907 B gz. Golden tests diregenerasi
(384 entri, termasuk expected_probability), parity Python↔TS di
`outputs/v2/parity_results.json`. Detector, mini-detector Home, dan batch
menampilkan persen; export batch menambah kolom `promotion_probability`.
NB pembanding tidak berubah.

## Limitasi

- Augmentasi dan holdout sama-sama sintetis buatan kami; holdout membuktikan
  generalisasi pola ajakan pendek, bukan performa dunia nyata.
- Keluarga frasa holdout tersulit adalah brand + urgensi generik
  ("<brand> buruan jangan sampai kelewatan") yang memang ambigu.
- Test asli sudah pernah dilihat di v1; angka v2 di sana adalah pembanding,
  bukan evaluasi buta.
- Brand yang benar-benar baru tetap OOV sebagai token utuh; yang dipelajari
  model adalah pola ajakannya.
