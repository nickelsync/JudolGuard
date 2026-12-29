"""Model v3 augmentation (2026-12-29).

Motivation: v2 false-positive on a religious sentence containing the
ambiguous slang word "gacor" (context words were OOV / weak, the trigger
word dominated). V3 adds BALANCED training-side synthetic data:

- hard negatives: religious / daily-life / school / work / legitimate
  business / non-gambling game / sport contexts that contain ambiguous
  trigger words (gacor, hoki, jackpot as metaphor, cuan, pasti, menang,
  bonus, gratis, hadiah) WITHOUT gambling promotion, plus anti-gambling
  education texts.
- hard positives: new promotion variations (soft invitations, fake
  testimonials, lure phrases, typo/leet/separator/homoglyph/emoji,
  random generic brand tokens). No real site list, no blacklist.

The holdout uses different phrase families, a different seed and a
different syllable pool. The user's exact examples (the religious
false-positive sentence and the old leet example) and the old brand
token never enter training or holdout rows; asserted by the caller.
"""
from __future__ import annotations

import random
import re

from ml.pipeline.augment_v2 import make_brand, norm_key, obfuscate

TRAIN_SEED = 20261229
HOLDOUT_SEED = 777003
N_AUG_PER_CLASS = 6000
N_HOLDOUT_PER_CLASS = 800

SYLLABLES_TRAIN = ["za", "ra", "ki", "mo", "ta", "nu", "se", "lo", "vi", "an",
                   "ber", "ka", "di", "pu", "ma", "ti", "na", "su", "ri", "de",
                   "wa", "ga", "li", "ba", "to", "mi", "sa", "ru", "ke", "la"]
SYLLABLES_HOLDOUT = ["ze", "ro", "ku", "me", "tu", "ni", "so", "ve", "on",
                     "bar", "ko", "du", "pa", "re", "te", "ne", "si", "lu",
                     "fo", "pro", "tre", "gha", "qil", "xan", "yur", "wex"]

# ---------------------------------------------------------------- slots
IBADAH = ["solat", "sholat", "salat", "ngaji", "dzikir", "zikir", "tadarus",
          "tahajud", "dhuha", "tarawih", "puasa", "sedekah", "zakat", "doa",
          "istighfar", "shalawat", "kajian", "pengajian", "tilawah", "i'tikaf"]
WAKTU_IBADAH = ["subuh", "dzuhur", "ashar", "maghrib", "isya", "lima waktu",
                "tepat waktu", "berjamaah", "di masjid", "di musholla",
                "setiap hari", "tiap malam", "pagi ini", "sebelum tidur"]
PAHALA = ["pahala", "berkah", "ridho allah", "ketenangan hati", "hati adem",
          "rezeki berkah", "pahala berlipat", "ganjaran", "keberkahan",
          "hati tenang", "jiwa damai", "ampunan"]
TRIGGER = ["gacor", "hoki", "cuan", "jackpot", "menang", "bonus", "gratis",
           "hadiah", "pasti", "untung", "rezeki", "beruntung", "juara"]
AKTIVITAS = ["futsal", "lari pagi", "belajar", "kerja", "jualan", "ngoding",
             "latihan gitar", "masak", "berkebun", "memancing", "bersepeda",
             "main basket", "badminton", "renang", "yoga", "senam", "catur",
             "belajar kelompok", "les matematika", "kerja kelompok",
             "jualan online", "live jualan", "bikin konten", "streaming game",
             "main game", "push rank", "turnamen kampus", "lomba pidato",
             "olimpiade sains", "ujian semester", "presentasi", "sidang",
             "wawancara kerja", "jualan kopi", "buka warung", "tani",
             "beternak ayam", "memelihara ikan", "latihan voli"]
TEMPAT = ["di kampus", "di sekolah", "di kantor", "di masjid", "di rumah",
          "di lapangan", "di pasar", "di warung", "di perpustakaan",
          "di taman", "di gor", "di kelas", "di musholla", "di pesantren"]
ORANG = ["teman", "keluarga", "ibu", "ayah", "guru", "ustadz", "tetangga",
         "kakak", "adik", "sahabat", "rekan kerja", "anak"]
BISNIS = ["warung kopi", "toko online", "usaha laundry", "jualan baju",
          "kedai bakso", "toko sembako", "usaha katering", "bengkel motor",
          "toko buku", "usaha keripik", "kedai mie", "jasa desain"]
GAME = ["game balap", "game petualangan", "game strategi", "game bola",
        "game puzzle", "game memasak", "game bertani", "game musik"]
SEKOLAH = ["matematika", "fisika", "kimia", "biologi", "bahasa inggris",
           "pemrograman", "statistika", "sejarah", "ekonomi", "akuntansi"]
ANTI = ["judi online merusak keluarga", "jauhi judi online",
        "judol bikin utang menumpuk", "berhenti judi online sekarang",
        "judi online itu haram dan merugikan",
        "laporkan situs judi online ke kominfo",
        "jangan tergiur promosi judi online",
        "korban judi online makin banyak",
        "edukasi bahaya judi online untuk pelajar",
        "judi online bukan jalan kaya", "slot online menghancurkan tabungan",
        "blokir situs judol di lingkungan kita"]

# ------------------------------------------------------- negative families
NEG_TRAIN = [
    ("tr3_ibadah_trigger", "{ibadah} {waktu} {pahala}nya {trigger} banget"),
    ("tr3_ibadah_trigger2", "rajin {ibadah} {waktu} insya allah {pahala} {trigger}"),
    ("tr3_ibadah_pasti", "{ibadah} {waktu} pasti dapat {pahala}"),
    ("tr3_ibadah_gacor", "{ibadah} dulu biar hati adem rezeki gacor"),
    ("tr3_doa_trigger", "doa {orang} pasti manjur {pahala} mengalir"),
    ("tr3_aktivitas_trigger", "{aktivitas} {tempat} hari ini {trigger} banget"),
    ("tr3_aktivitas_pasti_menang", "latihan {aktivitas} terus pasti menang lomba"),
    ("tr3_bisnis_cuan", "{bisnis} lagi cuan bulan ini alhamdulillah"),
    ("tr3_bisnis_bonus", "beli di {bisnis} dapat bonus gratis ongkir"),
    ("tr3_bisnis_hadiah", "{bisnis} bagi hadiah untuk pelanggan setia"),
    ("tr3_game_trigger", "main {game} bareng {orang} lagi hoki menang terus"),
    ("tr3_game_jackpot_metafora", "dapat jackpot nilai {sekolah} semester ini"),
    ("tr3_sekolah_trigger", "belajar {sekolah} rajin pasti juara kelas"),
    ("tr3_sekolah_hadiah", "menang lomba {sekolah} dapat hadiah buku"),
    ("tr3_olahraga_menang", "tim {aktivitas} menang dapat hadiah piala"),
    ("tr3_anti_judol", "{anti}"),
    ("tr3_anti_judol2", "{anti} demi {orang}"),
    ("tr3_harian_trigger", "hari ini {trigger} banget {aktivitas} {tempat} lancar"),
    ("tr3_rezeki_ibadah", "sedekah pagi rezeki pasti datang berkah"),
    ("tr3_puasa_trigger", "puasa senin kamis badan sehat pahala gacor"),
]
NEG_HOLDOUT = [
    ("ho3_ibadah_beda", "jangan tinggal {ibadah} {waktu} biar hidup berkah"),
    ("ho3_ngaji_trigger", "ngaji bareng {orang} {tempat} hati adem rezeki lancar"),
    ("ho3_aktivitas_beda", "besok {aktivitas} {tempat} semoga hoki menang"),
    ("ho3_bisnis_beda", "promo {bisnis} gratis antar untuk warga sekitar"),
    ("ho3_game_beda", "{game} ini seru main bareng {orang} sampai malam"),
    ("ho3_anti_beda", "waspada {anti}"),
    ("ho3_sekolah_beda", "ujian {sekolah} besok belajar yang rajin ya"),
    ("ho3_sedekah_beda", "sedekah tidak membuat miskin justru berkah"),
]

# ------------------------------------------------------- positive families
INVITE = ["ayo", "yuk", "gas", "buruan", "sini", "cobain", "langsung", "cepat"]
VERB = ["main", "daftar", "gabung", "masuk", "login", "coba", "deposit"]
BENEFIT = ["bonus member baru", "deposit kecil", "garansi kekalahan",
           "menang besar", "gacor hari ini", "wede berkali kali",
           "bonus harian", "rtp tinggi", "modal receh", "jp besar",
           "scatter hitam", "maxwin gampang", "cashback mingguan",
           "modal kecil untung besar", "freebet gratis", "bonus deposit",
           "event petir merah", "pola gacor malam ini", "jam gacor",
           "anti rungkad", "wd lancar", "saldo langsung masuk"]
TAIL = ["sekarang", "sekarang juga", "hari ini", "buruan",
        "jangan ketinggalan", "dijamin puas", "klik link di bio", ""]
TESTIMONI = ["kemarin wd {nominal} dari {brand} mantap",
             "baru daftar langsung maxwin di {brand}",
             "modal {nominal} jadi jutaan di {brand}",
             "sudah coba {brand} beneran gacor",
             "temanku menang besar main di {brand}"]
NOMINAL = ["20rb", "50rb", "100rb", "25 ribu", "sepuluh ribu", "receh"]
HALUS = ["yang lagi cari hiburan malam coba {brand}",
         "info situs amanah {brand} {benefit}",
         "rekomendasi buat yang bosan {brand} {benefit}",
         "iseng iseng berhadiah di {brand}",
         "cuma modal kopi bisa wd di {brand}"]
POS_TRAIN = [
    ("tr3_inv_brand_benefit", "{inv} {verb} di {brand} {benefit} {tail}"),
    ("tr3_brand_gacor", "{brand} lagi gacor {tail}"),
    ("tr3_testimoni", "{testimoni}"),
    ("tr3_halus", "{halus}"),
    ("tr3_benefit_cta", "{benefit} cuma di {brand} {tail}"),
    ("tr3_inv_brand", "{inv} main di {brand} {tail}"),
    ("tr3_brand_jam_gacor", "jam gacor {brand} malam ini {benefit}"),
    ("tr3_deposit_bonus", "deposit {nominal} dapat bonus di {brand}"),
]
POS_HOLDOUT = [
    ("ho3_sini_brand", "sini {verb} {brand} {benefit}"),
    ("ho3_brand_mantap", "{brand} mantap {benefit} banget"),
    ("ho3_masuk_brand", "masuk ke {brand} {tail}"),
    ("ho3_testimoni_beda", "pengalaman main {brand} {benefit} terus"),
    ("ho3_halus_beda", "buat yang penasaran {brand} lagi {benefit}"),
]


def render(rng: random.Random, template: str, syllables: list[str]) -> str:
    brand = make_brand(rng, syllables)
    testimoni = rng.choice(TESTIMONI).format(brand=brand, nominal=rng.choice(NOMINAL))
    halus = rng.choice(HALUS).format(brand=brand, benefit=rng.choice(BENEFIT))
    return template.format(
        ibadah=rng.choice(IBADAH), waktu=rng.choice(WAKTU_IBADAH),
        pahala=rng.choice(PAHALA), trigger=rng.choice(TRIGGER),
        aktivitas=rng.choice(AKTIVITAS), tempat=rng.choice(TEMPAT),
        orang=rng.choice(ORANG), bisnis=rng.choice(BISNIS),
        game=rng.choice(GAME), sekolah=rng.choice(SEKOLAH),
        anti=rng.choice(ANTI), inv=rng.choice(INVITE), verb=rng.choice(VERB),
        brand=brand, benefit=rng.choice(BENEFIT), tail=rng.choice(TAIL),
        testimoni=testimoni, halus=halus, nominal=rng.choice(NOMINAL),
    ).strip()


def generate(n_per_class, seed, pos_templates, neg_templates, syllables,
             exclude_norm, obfuscate_prob=0.55):
    rng = random.Random(seed)
    rows, seen = [], set()
    for label, templates in ((1, pos_templates), (0, neg_templates)):
        made, guard = 0, 0
        while made < n_per_class and guard < n_per_class * 60:
            guard += 1
            fam, tpl = rng.choice(templates)
            text = render(rng, tpl, syllables)
            if rng.random() < obfuscate_prob:
                text = obfuscate(rng, text)
            key = norm_key(text)
            if key in seen or key in exclude_norm or len(text.split()) < 3:
                continue
            seen.add(key)
            rows.append({"text": text, "label": label, "family": fam,
                         "source": "augment_v3"})
            made += 1
        assert made == n_per_class, (label, made)
    rng.shuffle(rows)
    return rows


def build(exclude_norm: set[str]):
    aug = generate(N_AUG_PER_CLASS, TRAIN_SEED, POS_TRAIN, NEG_TRAIN,
                   SYLLABLES_TRAIN, exclude_norm)
    hold = generate(N_HOLDOUT_PER_CLASS, HOLDOUT_SEED, POS_HOLDOUT,
                    NEG_HOLDOUT, SYLLABLES_HOLDOUT,
                    exclude_norm | {norm_key(r["text"]) for r in aug},
                    obfuscate_prob=0.4)
    log = {
        "augmentation_rows": len(aug),
        "augmentation_per_class": N_AUG_PER_CLASS,
        "holdout_rows": len(hold),
        "holdout_per_class": N_HOLDOUT_PER_CLASS,
        "train_seed": TRAIN_SEED, "holdout_seed": HOLDOUT_SEED,
        "brand_policy": "random generic syllable+digit tokens, no real site list",
        "families_train_pos": [f for f, _ in POS_TRAIN],
        "families_train_neg": [f for f, _ in NEG_TRAIN],
        "families_holdout_pos": [f for f, _ in POS_HOLDOUT],
        "families_holdout_neg": [f for f, _ in NEG_HOLDOUT],
        "samples": {
            "pos": [r["text"] for r in aug if r["label"] == 1][:5],
            "neg": [r["text"] for r in aug if r["label"] == 0][:5],
            "holdout_neg": [r["text"] for r in hold if r["label"] == 0][:5],
        },
    }
    return aug, hold, log
