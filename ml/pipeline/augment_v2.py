"""Model v2 synthetic short-text augmentation (2026-12-27).

Motivation: v1 missed short invitations whose only site-like token was an
unknown generic brand (OOV), e.g. an "ayo main di <brand>" pattern. This
generator adds BALANCED short texts to the TRAINING side only:

- promotion (label 1): short invitations (typo / leet / separator /
  homoglyph / caps / emoji variants) + a random generic brand token
  (random syllables + 2-4 digits). Brands are invented at generation time;
  there is no list of real gambling sites and no blacklist.
- non-promotion (label 0): the same surface patterns pointed at ordinary
  activities (futsal, studying, events, legitimate apps/games), so the
  model must not learn "ayo main = promotion" or "token with digits =
  promotion".

The synthetic holdout uses DIFFERENT phrase families, a different seed and
a partially different syllable pool, so it measures pattern generalization
rather than template memorization. The user's own test example and its
brand token are explicitly excluded from every generated row.
"""
from __future__ import annotations

import json
import random
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "v2"

USER_EXAMPLE_NORM = "4yo m4in d! mkdir999"
FORBIDDEN_TOKENS = {"mkdir999"}

TRAIN_SEED = 20261227
HOLDOUT_SEED = 777001
N_AUG_PER_CLASS = 3000
N_HOLDOUT_PER_CLASS = 600

SYLLABLES_TRAIN = [
    "za", "ra", "ki", "mo", "ta", "nu", "se", "lo", "vi", "an", "ber", "ka",
    "di", "pu", "ra", "ma", "ti", "na", "su", "ri", "de", "wa", "ga", "li",
    "ba", "to", "mi", "sa", "ru", "ke", "la", "no", "fi", "da", "pra", "tri",
]
SYLLABLES_HOLDOUT = [
    "ze", "ro", "ku", "me", "tu", "ni", "so", "la", "ve", "on", "bar", "ko",
    "du", "pa", "re", "mi", "te", "ne", "si", "ra", "do", "we", "gu", "le",
    "bo", "ta", "ma", "se", "ri", "ka", "lu", "na", "fo", "de", "pro", "tre",
]

INVITE = ["ayo", "yuk", "gas", "buruan", "cobain", "sini", "langsung", "cepat"]
PROMO_VERBS = ["main", "daftar", "gabung", "masuk", "coba", "login"]
PROMO_BENEFIT = [
    "bonus member baru", "deposit kecil", "garansi kekalahan", "menang besar",
    "gacor hari ini", "wede berkali kali", "bonus harian", "rtp tinggi",
    "modal receh", "jp besar", "scatter hitam", "maxwin gampang",
    "bonus new member", "cashback mingguan", "modal kecil untung besar",
]
PROMO_TAIL = ["sekarang", "sekarang juga", "hari ini", "buruan", "jangan ketinggalan", "dijamin puas", ""]

# --- training phrase families (ids prefixed tr_) ---------------------------
PROMO_TRAIN = [
    ("tr_inv_main_di_brand", "{inv} main di {brand}"),
    ("tr_inv_main_di_brand_tail", "{inv} main di {brand} {tail}"),
    ("tr_inv_verb_di_brand", "{inv} {verb} di {brand} {tail}"),
    ("tr_inv_main_brand", "{inv} main {brand}"),
    ("tr_main_di_brand_benefit", "main di {brand} {benefit}"),
    ("tr_daftar_brand_benefit", "daftar {brand} {benefit}"),
    ("tr_brand_benefit_cta", "{brand} {benefit} {tail}"),
    ("tr_inv_verb_brand_benefit", "{inv} {verb} {brand} {benefit}"),
    ("tr_brand_gacor", "{brand} lagi gacor {tail}"),
    ("tr_coba_brand", "cobain {brand} {benefit}"),
]
ACTIVITIES = [
    "futsal", "bola", "basket", "badminton", "voli", "lari pagi", "senam",
    "catur", "tenis meja", "renang", "sepedaan", "yoga", "belajar kelompok",
    "latihan musik", "masak bareng", "nonton film", "baca buku", "coding bareng",
]
PLACES = ["lapangan kampus", "taman kota", "gedung serbaguna", "kelas", "perpustakaan", "rumah teman", "gor", "aula"]
SUBJECTS = ["matematika", "bahasa inggris", "pemrograman", "statistika", "fisika", "akuntansi", "desain grafis", "data mining"]
APP_PURPOSE = ["belajar bahasa", "edit foto", "catatan kuliah", "latihan soal", "jadwal harian", "desain poster", "musik", "peta kampus"]
NONPROMO_TRAIN = [
    ("tr_inv_main_activity", "{inv} main {activity} di {place}"),
    ("tr_inv_main_activity_time", "{inv} main {activity} besok pagi"),
    ("tr_inv_belajar", "{inv} belajar {subject} di {place}"),
    ("tr_download_app_brand", "download aplikasi {brand} untuk {purpose}"),
    ("tr_app_brand_purpose", "aplikasi {brand} buat {purpose} enak dipakai"),
    ("tr_main_game_brand", "main game {brand} bareng teman seru banget"),
    ("tr_daftar_event", "daftar lomba {activity} di {place} {tail}"),
    ("tr_inv_activity_brand", "{inv} {activity} pakai aplikasi {brand}"),
    ("tr_main_di_place", "{inv} main di {place} nanti sore"),
    ("tr_gabung_komunitas", "{inv} gabung komunitas {activity} kampus"),
]

# --- holdout phrase families (ids prefixed ho_; different wording) ---------
PROMO_HOLDOUT = [
    ("ho_sini_verb_brand", "sini {verb} {brand} {tail}"),
    ("ho_brand_benefit_banget", "{brand} {benefit} banget"),
    ("ho_masuk_ke_brand", "masuk ke {brand} {benefit}"),
    ("ho_inv_ke_brand", "{inv} ke {brand} {tail}"),
    ("ho_brand_cta", "{brand} {tail} jangan sampai kelewatan"),
    ("ho_verb_brand_aja", "{verb} {brand} aja {benefit}"),
]
NONPROMO_HOLDOUT = [
    ("ho_nanti_activity", "nanti kita {activity} di {place} ya"),
    ("ho_jangan_lupa", "jangan lupa {activity} besok di {place}"),
    ("ho_kelas_subject", "kelas {subject} mulai jam sembilan di {place}"),
    ("ho_brand_app_enak", "{brand} enak buat {purpose} tiap hari"),
    ("ho_inv_activity_place", "{inv} {activity} di {place} akhir pekan"),
    ("ho_game_brand_santai", "game {brand} santai buat isi waktu luang"),
]

LEET = {"a": "4", "i": "1", "e": "3", "o": "0", "s": "5", "t": "7", "b": "8"}
HOMOGLYPH = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "x": "х", "y": "у"}
EMOJI = ["🔥", "💸", "✨", "🚀", "🎉", "⚽", "📚", "🎮"]


def norm_key(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold()
    return re.sub(r"\s+", " ", s).strip()


def make_brand(rng: random.Random, syllables: list[str]) -> str:
    n = rng.choice([2, 2, 3])
    core = "".join(rng.choice(syllables) for _ in range(n))
    if rng.random() < 0.85:
        core += str(rng.randint(10, 9999))
    return core


def _leet_word(rng: random.Random, w: str) -> str:
    return "".join(LEET.get(c, c) if c in LEET and rng.random() < 0.7 else c for c in w)


def _typo_word(rng: random.Random, w: str) -> str:
    if len(w) < 4:
        return w + rng.choice([w[-1], ""])
    op = rng.choice(["repeat", "drop", "swap", "double_mid"])
    i = rng.randrange(1, len(w) - 1)
    if op == "repeat":
        return w + w[-1] * rng.randint(1, 2)
    if op == "drop":
        return w[:i] + w[i + 1:]
    if op == "swap":
        return w[:i] + w[i + 1] + w[i] + w[i + 2:]
    return w[:i] + w[i] + w[i:]


def obfuscate(rng: random.Random, text: str) -> str:
    """Apply 0-2 surface transformations, like real obfuscated captions."""
    words = text.split()
    kind = rng.choices(
        ["none", "leet", "typo", "separator", "homoglyph", "caps", "emoji", "leet_typo"],
        weights=[22, 18, 16, 8, 7, 10, 8, 11],
    )[0]
    if kind == "none":
        return text
    if kind == "caps":
        return text.upper()
    if kind == "emoji":
        return f"{rng.choice(EMOJI)} {text} {rng.choice(EMOJI)}"
    out = []
    for w in words:
        is_brand_like = bool(re.search(r"\d", w))
        if kind in ("leet", "leet_typo") and not is_brand_like and rng.random() < 0.8:
            w = _leet_word(rng, w)
        if kind in ("typo", "leet_typo") and not is_brand_like and rng.random() < 0.45:
            w = _typo_word(rng, w)
        if kind == "separator" and not is_brand_like and len(w) >= 4 and rng.random() < 0.5:
            sep = rng.choice([".", "_", "-"])
            w = sep.join(list(w))
        if kind == "homoglyph" and rng.random() < 0.8:
            w = "".join(HOMOGLYPH.get(c, c) for c in w)
        out.append(w)
    return " ".join(out)


def render(rng: random.Random, template: str, syllables: list[str]) -> str:
    return template.format(
        inv=rng.choice(INVITE),
        verb=rng.choice(PROMO_VERBS),
        brand=make_brand(rng, syllables),
        benefit=rng.choice(PROMO_BENEFIT),
        tail=rng.choice(PROMO_TAIL),
        activity=rng.choice(ACTIVITIES),
        place=rng.choice(PLACES),
        subject=rng.choice(SUBJECTS),
        purpose=rng.choice(APP_PURPOSE),
    ).strip()


def generate(
    n_per_class: int,
    seed: int,
    promo_templates: list[tuple[str, str]],
    nonpromo_templates: list[tuple[str, str]],
    syllables: list[str],
    exclude_norm: set[str],
) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    seen: set[str] = set()
    for label, templates in ((1, promo_templates), (0, nonpromo_templates)):
        made = 0
        attempts = 0
        while made < n_per_class:
            attempts += 1
            assert attempts < n_per_class * 60, "generator cannot reach quota"
            family, template = templates[rng.randrange(len(templates))]
            text = obfuscate(rng, render(rng, template, syllables))
            key = norm_key(text)
            if key in seen or key in exclude_norm or key == USER_EXAMPLE_NORM:
                continue
            if FORBIDDEN_TOKENS & set(re.findall(r"\w+", key)):
                continue
            seen.add(key)
            rows.append({"text": text, "label": label, "family": family})
            made += 1
    rng.shuffle(rows)
    return rows


def build(exclude_norm: set[str]) -> tuple[list[dict], list[dict], dict]:
    aug = generate(N_AUG_PER_CLASS, TRAIN_SEED, PROMO_TRAIN, NONPROMO_TRAIN,
                   SYLLABLES_TRAIN, exclude_norm)
    holdout = generate(N_HOLDOUT_PER_CLASS, HOLDOUT_SEED, PROMO_HOLDOUT,
                       NONPROMO_HOLDOUT, SYLLABLES_HOLDOUT,
                       exclude_norm | {norm_key(r["text"]) for r in aug})
    log = {
        "schema_version": 1,
        "purpose": "v2 short invitation + generic brand augmentation, training side only",
        "train_seed": TRAIN_SEED,
        "holdout_seed": HOLDOUT_SEED,
        "augmentation_rows": len(aug),
        "augmentation_per_class": N_AUG_PER_CLASS,
        "holdout_rows": len(holdout),
        "holdout_per_class": N_HOLDOUT_PER_CLASS,
        "brand_policy": "random syllable combinations + 2-4 digits, invented per row; no real site names, no brand list",
        "user_example_excluded": True,
        "forbidden_tokens_excluded": sorted(FORBIDDEN_TOKENS),
        "train_families": [f for f, _ in PROMO_TRAIN + NONPROMO_TRAIN],
        "holdout_families": [f for f, _ in PROMO_HOLDOUT + NONPROMO_HOLDOUT],
        "families_disjoint": not (
            {f for f, _ in PROMO_TRAIN + NONPROMO_TRAIN}
            & {f for f, _ in PROMO_HOLDOUT + NONPROMO_HOLDOUT}
        ),
        "obfuscations": ["leet", "typo", "separator", "homoglyph", "caps", "emoji", "none"],
        "samples": {
            "aug_promo": [r["text"] for r in aug if r["label"] == 1][:8],
            "aug_nonpromo": [r["text"] for r in aug if r["label"] == 0][:8],
            "holdout_promo": [r["text"] for r in holdout if r["label"] == 1][:8],
            "holdout_nonpromo": [r["text"] for r in holdout if r["label"] == 0][:8],
        },
    }
    return aug, holdout, log


if __name__ == "__main__":
    aug, holdout, log = build(set())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "augmentation_log.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(log, ensure_ascii=False, indent=2))
