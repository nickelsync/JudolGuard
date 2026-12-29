#!/usr/bin/env python3
"""Kolektor komentar publik YouTube via YouTube Data API v3 resmi.

Tujuan: mengumpulkan KANDIDAT komentar berbahasa Indonesia dari video yang
terbit sejak 2026-01-01 untuk JudolGuard v4. Kata kunci pencarian hanya
dipakai untuk menemukan video/kandidat, BUKAN untuk memberi label final.
Label JUDOL / BUKAN_JUDOL wajib diisi manusia mengikuti
outputs/v4/PANDUAN_PELABELAN.md (aturan proyek: label tidak boleh berasal
dari keyword classifier atau LLM).

Privasi: nama akun, channel ID komentator, dan comment ID TIDAK disimpan.
Yang disimpan hanya teks komentar publik, tanggal komentar, dan metadata
video (video_id, judul, tanggal terbit video, kata kunci pencarian).
Baris didedup berdasarkan teks ternormalisasi.

API key dibaca dari environment YOUTUBE_API_KEY, tidak pernah di-hardcode
dan tidak dicetak ke log/output.

Kuota (unit per hari, kuota default 10.000):
  search.list        = 100 unit per panggilan
  commentThreads.list = 1 unit per panggilan (maks 100 komentar/panggilan)
Skrip menghitung estimasi kuota sebelum jalan dan berhenti bila melewati
--quota-budget.

Contoh:
  # Lihat rencana + estimasi kuota tanpa memanggil API:
  python -m ml.pipeline.collect_youtube --dry-run

  # Kumpulkan sungguhan (butuh key):
  export YOUTUBE_API_KEY="..."   # di Windows: set YOUTUBE_API_KEY=...
  python -m ml.pipeline.collect_youtube --max-videos-per-query 10 \
      --max-comments-per-video 200 --out data/raw_v4/youtube_kandidat.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

API_BASE = "https://www.googleapis.com/youtube/v3"
QUOTA_SEARCH = 100
QUOTA_COMMENT_THREADS = 1

# Kata kunci hanya untuk MENEMUKAN kandidat video. Campuran topik judol,
# anti-judol/edukasi, dan topik umum Indonesia agar kandidat negatif
# (komentar keseharian/religius/game) ikut terkumpul.
DEFAULT_QUERIES = [
    "judi online indonesia",
    "slot gacor hari ini",
    "bahaya judi online",
    "stop judi online",
    "gameplay game indonesia",
    "kajian islam indonesia",
    "berita indonesia hari ini",
    "tutorial masak indonesia",
]

FIELDS = [
    "text",
    "label",  # sengaja kosong: diisi manusia
    "source",
    "comment_published_at",
    "video_id",
    "video_title",
    "video_published_at",
    "search_query",
]


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def api_get(endpoint: str, params: dict, api_key: str) -> dict:
    params = {**params, "key": api_key}
    url = f"{API_BASE}/{endpoint}?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "JudolGuard-collector/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:500]
        # Jangan pernah mencetak URL karena mengandung API key.
        raise SystemExit(f"API error HTTP {e.code} pada {endpoint}: {body}") from None
    except urllib.error.URLError as e:
        raise SystemExit(f"Gagal terhubung ke YouTube API ({endpoint}): {e.reason}") from None


def search_videos(query: str, published_after: str, max_videos: int, api_key: str) -> list[dict]:
    videos, page_token = [], None
    while len(videos) < max_videos:
        params = {
            "part": "snippet",
            "type": "video",
            "q": query,
            "publishedAfter": published_after,
            "relevanceLanguage": "id",
            "regionCode": "ID",
            "order": "date",
            "maxResults": min(50, max_videos - len(videos)),
        }
        if page_token:
            params["pageToken"] = page_token
        data = api_get("search", params, api_key)
        for item in data.get("items", []):
            sn = item.get("snippet", {})
            videos.append(
                {
                    "video_id": item["id"]["videoId"],
                    "video_title": sn.get("title", ""),
                    "video_published_at": sn.get("publishedAt", ""),
                    "search_query": query,
                }
            )
        page_token = data.get("nextPageToken")
        if not page_token:
            break
    return videos[:max_videos]


def fetch_comments(video: dict, max_comments: int, published_after: str, api_key: str) -> list[dict]:
    rows, page_token = [], None
    while len(rows) < max_comments:
        params = {
            "part": "snippet",
            "videoId": video["video_id"],
            "maxResults": min(100, max_comments - len(rows)),
            "order": "time",
            "textFormat": "plainText",
        }
        if page_token:
            params["pageToken"] = page_token
        try:
            data = api_get("commentThreads", params, api_key)
        except SystemExit as e:
            # Komentar dimatikan pada video ini bukan kegagalan fatal.
            if "commentsDisabled" in str(e) or "403" in str(e):
                print(f"  lewati {video['video_id']}: komentar tidak tersedia", file=sys.stderr)
                return rows
            raise
        for item in data.get("items", []):
            sn = item["snippet"]["topLevelComment"]["snippet"]
            published = sn.get("publishedAt", "")
            if published and published < published_after:
                continue
            text = (sn.get("textDisplay") or "").strip()
            if not text:
                continue
            rows.append(
                {
                    "text": text,
                    "label": "",
                    "source": "youtube_api_v3",
                    "comment_published_at": published,
                    "video_id": video["video_id"],
                    "video_title": video["video_title"],
                    "video_published_at": video["video_published_at"],
                    "search_query": video["search_query"],
                }
            )
        page_token = data.get("nextPageToken")
        if not page_token:
            break
    return rows[:max_comments]


def estimate_quota(n_queries: int, max_videos: int, max_comments: int) -> int:
    search_calls = n_queries * max(1, -(-max_videos // 50))
    comment_calls = n_queries * max_videos * max(1, -(-max_comments // 100))
    return search_calls * QUOTA_SEARCH + comment_calls * QUOTA_COMMENT_THREADS


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", nargs="*", default=DEFAULT_QUERIES, help="kata kunci pencarian video")
    ap.add_argument("--published-after", default="2026-01-01T00:00:00Z",
                    help="hanya video/komentar terbit setelah waktu ini (RFC 3339)")
    ap.add_argument("--max-videos-per-query", type=int, default=10)
    ap.add_argument("--max-comments-per-video", type=int, default=200)
    ap.add_argument("--quota-budget", type=int, default=9000, help="batas unit kuota run ini")
    ap.add_argument("--out", default="data/raw_v4/youtube_kandidat.csv")
    ap.add_argument("--dry-run", action="store_true", help="tampilkan rencana + estimasi kuota, tanpa API")
    args = ap.parse_args()

    est = estimate_quota(len(args.queries), args.max_videos_per_query, args.max_comments_per_video)
    print(f"Kueri: {len(args.queries)} | video/kueri maks {args.max_videos_per_query} | "
          f"komentar/video maks {args.max_comments_per_video}")
    print(f"Estimasi kuota run ini: {est} unit (budget {args.quota_budget}, kuota harian default 10.000)")
    print(f"Filter tanggal: terbit setelah {args.published_after}")
    if est > args.quota_budget:
        print("Estimasi melewati budget; kurangi --max-videos-per-query/--max-comments-per-video.",
              file=sys.stderr)
        return 2
    if args.dry_run:
        print("Dry-run: tidak ada panggilan API. Set YOUTUBE_API_KEY lalu jalankan tanpa --dry-run.")
        return 0

    api_key = os.environ.get("YOUTUBE_API_KEY", "").strip()
    if not api_key:
        print("ERROR: environment YOUTUBE_API_KEY belum diset.\n"
              "Buat API key di Google Cloud Console (aktifkan YouTube Data API v3), lalu:\n"
              '  Linux/macOS : export YOUTUBE_API_KEY="key-kamu"\n'
              "  Windows cmd : set YOUTUBE_API_KEY=key-kamu\n"
              "Jangan menaruh key di kode, CSV, atau chat.", file=sys.stderr)
        return 2

    seen: set[str] = set()
    out_path = Path(args.out)
    if out_path.exists():  # lanjutkan tanpa duplikat dari run sebelumnya
        with out_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                seen.add(normalize(row.get("text", "")))
        print(f"File lama ditemukan: {len(seen)} teks unik, akan didedup terhadapnya.")

    new_rows: list[dict] = []
    for query in args.queries:
        print(f"Mencari video: {query!r}")
        for video in search_videos(query, args.published_after, args.max_videos_per_query, api_key):
            for row in fetch_comments(video, args.max_comments_per_video, args.published_after, api_key):
                key = normalize(row["text"])
                if key and key not in seen:
                    seen.add(key)
                    new_rows.append(row)
        print(f"  total kandidat unik sejauh ini: {len(new_rows)}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out_path.exists()
    with out_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerows(new_rows)
    print(f"Selesai {datetime.now(timezone.utc).isoformat()}: {len(new_rows)} komentar kandidat baru "
          f"-> {out_path}. Label masih kosong, isi manual per PANDUAN_PELABELAN.md.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
