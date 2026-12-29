# Panduan Pelabelan Manual JudolGuard v4

Label diisi **manusia** (Andhika/kelompok). Label tidak boleh berasal dari
keyword classifier, regex, atau LLM — itu aturan keras proyek. Kata kunci
pencarian YouTube hanya mengumpulkan kandidat, bukan menentukan label.

Template: `template_pelabelan_manual.csv`
(kolom `text,label,source,comment_published_at,video_id,video_title,
video_published_at,search_query`). Isi kolom `label` dengan `1` atau `0`,
atau kosongkan bila ragu — baris ragu dibuang saat training, bukan ditebak.

## Label 1 — JUDOL (promosi judi online)

Komentar yang mempromosikan judi online, ditandai salah satu:

- Ajakan bermain/daftar/deposit, termasuk ajakan halus ("coba di sini kak").
- Menyebut brand/situs judi dalam konteks promosi, termasuk brand yang
  disisipkan di tengah komentar biasa, typo/leet/pemisah huruf.
- Klaim keuntungan, testimoni kemenangan, iming-iming bonus/jackpot/WD.
- Tautan atau arahan ke situs judi (termasuk "link di bio/profil").

## Label 0 — BUKAN_JUDOL

- Komentar keseharian, religius, sekolah, kerja, bisnis legit, olahraga,
  game non-judi — **termasuk yang memakai kata ambigu** seperti gacor,
  hoki, cuan, jackpot metafora, bonus legit, gratis, hadiah lomba dalam
  konteks non-promosi. Contoh: "solat 5 waktu pahala pasti gacor" = 0.
- Anti-judol, edukasi bahaya judi, kritik, laporan, berita tentang judol.
- Penyebutan judi secara netral tanpa ajakan/brand promosi.
- Keluhan korban judi tanpa mempromosikan situs mana pun.

## Aturan batas

- Brand disebut + konteks promosi = 1. Brand disebut untuk mengkritik/
  melaporkan = 0.
- "Gacor/hoki/cuan" saja tidak cukup untuk label 1; lihat konteksnya.
- Sarkasme anti-judol = 0. Testimoni "menang" yang mengarahkan ke situs = 1.
- Ragu → kosongkan label, jangan memaksa. Target: dua pelabel untuk
  sebagian sampel dan catat kesepakatannya bila waktu memungkinkan.
- Jangan mengubah teks komentar; preprocessing adalah tugas pipeline.
- Nama akun komentator tidak disimpan dan tidak perlu dicatat.
