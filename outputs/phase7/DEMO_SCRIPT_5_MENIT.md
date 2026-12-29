# Naskah Demo JudolGuard — 5 Menit

Persiapan sebelum mulai: `npm run build && npm run preview`, buka halaman
Home, siapkan tab Detect. Tiga teks demo di bawah sudah diverifikasi dengan
model terdeploy pada 25 Desember 2026 (skor nyata tercantum). Brand pada
teks demo dimasking (`[SITUS]`); jangan ganti dengan nama situs asli.

## 0:00–0:40 — Masalah

> "Promosi judi online menyebar lewat caption media sosial, sering dengan
> ejaan yang sengaja dikaburkan supaya lolos filter kata kunci, misalnya
> `m0d4l` atau huruf yang dipisah-pisah. JudolGuard mengklasifikasikan teks
> berbahasa Indonesia sebagai promosi atau non-promosi memakai model yang
> kami latih sendiri — bukan daftar kata kunci, bukan LLM. Semua inferensi
> berjalan di browser; teks tidak dikirim ke mana pun."

Tunjukkan Home: stat cards dibaca dari artefak (9.628 sampel bersih,
6 algoritma, model terdeploy Linear SVM, test macro-F1 0,9864 pada dataset
dan protokol kami).

## 0:40–1:30 — Data

Buka halaman Dataset.

> "Datanya gabungan dua sumber. Pertama, caption asli Facebook, TikTok, dan
> X dari dataset Hugging Face Ekaputra 2026. Kedua, 5.000 teks template
> sintetis dengan tujuh teknik pengaburan. Setelah deduplikasi teks
> ternormalisasi — 400 baris HF terbuang, termasuk satu konflik label —
> tersisa 9.628 baris: 5.759 non-promosi, 3.869 promosi. Hanya teks yang
> jadi fitur; platform dan teknik hanya metadata analisis. Kami selalu
> melaporkan metrik per sumber karena subset template jauh lebih mudah
> daripada caption asli."

## 1:30–2:20 — Pipeline

Buka Preprocessing Lab, tempel contoh obfuscated, tunjukkan langkahnya.

> "Preprocessing P-full menormalkan pengaburan: NFKC untuk font unicode,
> pemetaan homoglyph dan leet, penggabungan huruf terpisah, lalu stopword
> dibuang tetapi negasi seperti 'jangan' dan 'tidak' dipertahankan.
> Fiturnya TF-IDF unigram+bigram, vocab 16.784 term. Enam algoritma dilatih
> dan dituning dengan cross-validation di data train saja; test set
> dievaluasi tepat satu kali setelah model dipilih."

## 2:20–3:10 — Perbandingan model

Buka halaman Models, lalu Experiments sekilas.

> "Linear SVM menang CV macro-F1 0,9813, diikuti Random Forest 0,9803 dan
> Naive Bayes 0,9774. Di test satu kali SVM 0,9864 — tetapi per sumber,
> caption asli HF 0,9717 sedangkan template upload 1,0000. Angka gabungan
> terangkat subset template, jadi kami tidak mengklaim itu sebagai
> generalisasi dunia nyata. Holdout-nya jujur: template yang belum pernah
> dilihat turun ke 0,8254, platform TikTok 0,7285, transfer antar-sumber
> 0,68–0,74."

## 3:10–4:20 — Deteksi langsung (3 teks siap)

Buka Detect. Tempel satu per satu, klik Analyze (atau Ctrl+Enter), tunjuk
verdict, skor margin, dan n-gram pendorongnya.

1. **Promosi jelas** — verdict terverifikasi **PROMOTION DETECTED**,
   model score **+0,579**:

   > Promo member baru di [SITUS]: deposit kecil, bonus new member, garansi
   > kekalahan, klaim sekarang juga!

   "Skornya margin SVM, bukan probabilitas. Kata pendorong terkuatnya
   bonus, situs, member, deposit — bobot model, bukan daftar kata kami."

2. **Non-promosi** — verdict terverifikasi **NON-PROMOTION**,
   model score **−1,170**:

   > Besok ada kelas data mining jam delapan pagi, jangan lupa bawa laptop
   > dan catatan minggu lalu ya.

3. **Ambigu / anti-judol** — verdict terverifikasi **NON-PROMOTION**,
   model score **−0,803**:

   > Jangan main judi online, bonus dan jackpot itu jebakan, lebih baik
   > uangnya ditabung untuk kebutuhan keluarga.

   "Teks ini menyebut bonus dan jackpot, tetapi negasi 'jangan' dan konteks
   peringatannya membuat model condong ke non-promosi. Ini contoh kenapa
   konteks mengalahkan kata kunci — dan juga contoh batasnya: teks pendek
   atau hanya nama brand sering lolos, itu pola false negative terbanyak
   kami."

Cadangan bila ingin menunjukkan kasus berita: "Pemerintah memblokir situs
judi online yang menawarkan bonus deposit kepada masyarakat." terverifikasi
NON-PROMOTION, skor −0,179 (dekat batas — bagus untuk membahas
ketidakpastian margin kecil).

## 4:20–5:00 — Limitasi dan penutup

Buka About.

> "Limitasinya kami tulis terbuka: dilatih pada caption Facebook/TikTok/X
> plus teks template, Facebook/TikTok/X only, not validated for
> WhatsApp/SMS, dan hasilnya not legal evidence — tetap perlu review
> manusia. Model diekspor ke JSON 202 KB gzip dan implementasi
> TypeScript-nya lolos parity 384/384 terhadap Python, jadi yang berjalan
> di browser persis model yang kami latih."

## Jawaban Q&A siap pakai

- **Kenapa bukan keyword saja?** "Karena pengaburan ejaan mengalahkan daftar
  kata, dan kata yang sama muncul di teks anti-judol. Model belajar bobot
  konteks dari data; contoh ambigu tadi menunjukkan bedanya. Aturan mata
  kuliah juga mewajibkan training."
- **Kenapa SVM?** "CV macro-F1 tertinggi pada protokol kami, recall kelas
  promosi tertinggi di pool seri, dan bobot linearnya trivial diekspor ke
  JSON untuk browser. Bukan klaim SVM terbaik secara umum — terbaik pada
  dataset dan protokol ini."
- **Apakah dilatih sendiri?** "Ya. Pipeline Python di `ml/`: audit,
  cleaning, split seed 42, TF-IDF di dalam fold, tuning, evaluasi test satu
  kali, ekspor JSON. Tidak ada classifier pretrained atau API AI."
- **Kalau teks WhatsApp/SMS bagaimana?** "Belum tervalidasi. Distribusinya
  beda; holdout transfer kami 0,68–0,74 menunjukkan penurunan nyata di luar
  distribusi latih. Perlu data berlabel dari kanal itu sebelum diklaim."
- **Kenapa angka test tinggi tapi holdout rendah?** "Test acak berbagi
  template dan platform yang sama dengan train, jadi mengukur interpolasi.
  Holdout template/platform/sumber mengukur ekstrapolasi ke pola baru, dan
  di sanalah model lemah. Keduanya kami laporkan; yang kedua adalah batas
  jujurnya."

## Rencana cadangan bila demo gagal

- Aplikasi tidak terbuka: tunjukkan screenshot di
  `outputs/phase5/screenshots/` (detector promosi/non-promosi, dataset,
  models, experiments) dan tabel `outputs/phase7/REPORT_TABLES.md`.
- Artefak gagal dimuat: itu memang perilaku yang dirancang — error eksplisit
  dan prediksi nonaktif, tanpa fallback. Jelaskan sebagai fitur keamanan,
  lalu pakai screenshot.
- Internet mati: tidak masalah; aplikasi dan artefak lokal, inferensi tanpa
  network. Jalankan `npm run preview` dari build yang sudah ada.
