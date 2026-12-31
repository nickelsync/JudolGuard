"""Prepare 4,000 additional labeled rows from public data and synthetic examples."""
from __future__ import annotations

import argparse
import random
from zipfile import ZipFile

import pandas as pd

from ml.pipeline.augment_v2 import make_brand
from ml.pipeline.train_v4 import ROOT, prep
from ml.pipeline.train_v4_1 import REGRESSION_CASES, contextual_negatives, feature_keys, training_data

OUT = ROOT / "outputs/v4_2"
ADDITIONS = OUT / "training_additions.csv"
SEED = 4211
# Standalone slang and acronyms are deliberately labeled as ambiguous negatives.
AMBIGUOUS = ("gacor", "jp", "wd", "rtp")
SYLLABLES = ["ba", "cik", "de", "fu", "gem", "ha", "jo", "ken", "lir", "mes",
             "nu", "on", "par", "qe", "rim", "sen", "tor", "ung", "vi", "wul"]
INLINE = ("🔥", "🎰", "💸", "💥", "🎉", "✨", "⚡", "💯", "👉", "🍀", "🎮", "🙌")
LEET = str.maketrans("aegios", "43g105")
EVERYDAY = ("yuk", "banget", "asli", "nih", "besok", "bro", "terus", "dong", "mantap",
            "kerja", "burung", "kicau", "latihan", "main gitar", "sarapan", "jualan")
SUBJECTS = ("fisika", "biologi", "matematika", "olahraga", "musik", "sejarah",
            "seni tari", "bahasa", "prakarya", "kimia", "geografi", "ekonomi")
PROMOTION = {
    "short": (300, ("wd slot {brand}", "jp slot {brand}", "rtp slot {brand}", "{brand} maxwin",
                    "bet {brand}", "freebet {brand}", "slot {brand}", "togel {brand}")),
    "site": (300, ("slot {site}", "rtp slot {site}", "daftar slot via {link}", "cek {site} buat freebet",
                   "klaim bonus deposit di {link}", "gas spin lewat {link}", "{site} situs togel")),
    "emoji": (250, ("{emoji}{brand}{emoji} slot bonus", "jp slot{emoji}{brand}",
                    "{emoji}maxwin {brand} {emoji}", "spin{emoji}{brand}{emoji} modal receh",
                    "{emoji}{brand} bagi freebet {emoji}")),
    "symbol": (250, ("s|l|o|t: {brand}", "r•t•p {brand}.example", "j/p {brand} 💸",
                     "s+l+o+t gacor {brand}", "w.d {brand} baru cair", "𝐬𝐥𝐨𝐭✦{brand}",
                     "𝗗𝗘𝗣𝗢𝗦𝗜𝗧 {brand} → saldo masuk", "{brand} s\u200bl\u200bo\u200bt")),
    "leet": (250, ("{leet_brand} d3p0s1t receh", "w3d3 {brand}", "5l07 {brand} gacor",
                   "rtp 4k71f {brand}", "p0l4 5c4773r {brand}", "m4xw1n via {leet_brand}")),
    "long": (250, ("barusan withdraw {amount} dari {brand}, cek link bio kalau mau coba spin",
                   "yang nyari slot harian merapat, {brand} lagi kasih bonus deposit {amount}",
                   "di {site} ada freebet untuk akun baru, masuk dan klaim sebelum malam",
                   "aku coba pola scatter di {brand} semalam, akhirnya maxwin, buruan coba")),
}
NON_PROMOTION = {
    "short": (136, ("gacor {everyday}", "{everyday} gacor", "{emoji} gacor {everyday}",
                    "gacor {everyday} banget", "wd harddisk {brand}", "rtp siaran {brand}",
                    "{subject} dua jp", "jp pelajaran {subject}", "jp tabel {subject}",
                    "rtp tv siaran {subject}", "wd laptop merek {brand}", "wd storage {brand}")),
    "site": (100, ("jadwal kelas {site}", "unduh materi dari {link}", "{site} katalog buku",
                   "cek promo roti {site}", "{site} promo makanan",
                   "reservasi lapangan di {link}", "cek poster acara di {site}",
                   "laporkan iklan slot di {link}", "jangan klik situs judi {site}")),
    "emoji": (80, ("{emoji} {brand} juara lomba {emoji}", "makan dulu {emoji} {brand}",
                    "main basket{emoji}{brand}", "{emoji} tim {brand} menang {emoji}",
                    "{emoji} hadiah buku buat {brand}", "🔥 stream {brand} lancar 🔥")),
    "symbol": (80, ("📚 kelas 𝗕𝗔𝗛𝗔𝗦𝗔/{brand}", "g•a•c•o•r kicauan {brand}",
                     "{brand} | h4d14h lomba", "{brand} ✦ k0p1 pagi",
                     "b-u-k-a toko {brand}!!!", "WD/{brand} penyimpanan laptop")),
}
CHALLENGE = (
    ("short", "RTP slot", 1), ("short", "JP slot ⚡", 1),
    ("short", "spin togel", 1), ("short", "BONUS DEPO", 1),
    ("short", "JP Jepang", 0), ("short", "bb", 0), ("short", "RTP TV", 0),
    ("short", "WD laptop", 0), ("short", "ayo ngaji", 0),
    ("site", "Main slot di https://cendana27.example/play", 1),
    ("site", "klaim freebet di ayun71.example", 1),
    ("site", "Daftar togel lewat www.gemaloto.example", 1),
    ("site", "Jadwal ujian https://sekolah.example/jadwal", 0),
    ("site", "Promo roti di dapurpagi.example", 0),
    ("site", "Laporkan iklan slot di https://aduan.example/form", 0),
    ("symbol", "S⚡L⚡O⚡T bonus depo", 1),
    ("symbol", "𝐬𝐥𝐨𝐭 🎰 m4xw1n", 1),
    ("symbol", "s\u200bl\u200bo\u200bt rtp tinggi", 1),
    ("symbol", "m-a-k-a-n dulu 🔥", 0),
    ("symbol", "✦ H4D14H buku lomba! ✦", 0),
    ("symbol", "ＣＥＫ jadwal latihan ⚽", 0),
    ("emoji", "🎰🎰 scatter 🔥 cair 💸", 1),
    ("emoji", "💸 bonus spin 🎰 daftar", 1),
    ("emoji", "🔥 gacor burungnya 🎉", 0),
    ("emoji", "🎰🎮 bahas desain game", 0),
    ("emoji", "🔥🔥", 0),
    ("long", "modal seribu langsung spin, cek link biar bonusnya cair", 1),
    ("long", "daftar togel sekarang, cashback tersedia buat akun baru", 1),
    ("long", "besok ada kelas sholat berjamaah, silakan cek jadwal di situs sekolah", 0),
    ("long", "Jangan ikut main slot sekalipun iklannya janji pasti jackpot", 0),
)


def row_keys(cleaned):
    keys = feature_keys(cleaned)
    return keys.where(keys != "", cleaned)


def unique_rows(rows, excluded):
    rows = rows.copy()
    rows["text"] = rows["text"].str.replace(r"@\w+", "@user", regex=True).str.strip()
    keys = row_keys(prep(rows["text"]))
    rows["key"] = keys.to_numpy()
    rows = rows[~rows["key"].isin(excluded) & rows["key"].ne("")]
    consistent = rows.groupby("key")["label"].transform("nunique").eq(1)
    return rows[consistent].drop_duplicates("key")


def synthetic_rows(excluded):
    rng = random.Random(SEED)
    for label, families in ((1, PROMOTION), (0, NON_PROMOTION)):
        for family, (count, templates) in families.items():
            made = 0
            for _ in range(count * 40):
                brand = make_brand(rng, SYLLABLES)
                host = f"{brand}.example"
                text = rng.choice(templates).format(
                    brand=brand, leet_brand=brand.translate(LEET), site=host,
                    link=f"https://{host}/{rng.choice(['info', 'baca', 'member', 'daftar'])}",
                    emoji=rng.choice(INLINE), amount=rng.choice(("25rb", "75rb", "200rb", "500rb")),
                    everyday=rng.choice(EVERYDAY), subject=rng.choice(SUBJECTS),
                )
                key = row_keys(prep([text])).iloc[0]
                if key in excluded:
                    continue
                excluded.add(key)
                yield {"text": text, "label": label, "source": "synthetic", "family": family}
                made += 1
                if made == count:
                    break
            if made != count:
                raise ValueError(f"{family}: needed {count} unique rows, got {made}")


def make_data(youtube_zip):
    base, _, holdouts, _ = training_data()
    excluded = set(row_keys(prep(base["text"])))
    for rows in holdouts.values():
        excluded.update(row_keys(prep(rows["text"])))
    excluded.update(row_keys(prep([text for text, _ in REGRESSION_CASES.values()])))
    excluded.update(row_keys(prep([text for _, text, _ in CHALLENGE])))
    excluded.update(row_keys(contextual_negatives(excluded)))

    with ZipFile(youtube_zip) as zf, zf.open("youtube_chat_jogja_clean.csv") as file:
        youtube = pd.read_csv(file, usecols=["message", "label"], keep_default_na=False)
    youtube = unique_rows(youtube.rename(columns={"message": "text"}), excluded)
    # Retain every unique positive from the stream and sample the negatives.
    positives = youtube[youtube["label"] == 1]
    negatives = youtube[youtube["label"] == 0].sample(n=1200 - len(positives), random_state=SEED)
    youtube = pd.concat([positives, negatives]).assign(source="yaemico_youtube", family="real")
    excluded.update(youtube["key"])

    smsa = pd.read_parquet(ROOT / "data/external_v3/smsa_train.parquet", columns=["texts"])
    smsa = smsa.rename(columns={"texts": "text"}).assign(label=0)
    smsa = unique_rows(smsa[smsa["text"].str.len().between(10, 220)], excluded)
    smsa = smsa.sample(n=800, random_state=SEED).assign(source="smsa", family="real")
    excluded.update(smsa["key"])

    ambiguous = [
        {"text": text, "label": 0, "source": "synthetic", "family": "ambiguous_alone"}
        for text in AMBIGUOUS
    ]
    excluded.update(AMBIGUOUS)
    generated = pd.DataFrame([*ambiguous, *synthetic_rows(excluded)])
    return pd.concat([youtube.drop(columns="key"), smsa.drop(columns="key"), generated],
                     ignore_index=True).sample(frac=1, random_state=SEED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--youtube-zip", required=True, help="Kaggle yaemico/deteksi-judi-online v1")
    rows = make_data(parser.parse_args().youtube_zip)
    OUT.mkdir(parents=True, exist_ok=True)
    rows[["text", "label", "source", "family"]].to_csv(ADDITIONS, index=False, lineterminator="\n")
    print(rows.groupby(["source", "label"]).size().to_string())


if __name__ == "__main__":
    main()
