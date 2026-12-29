"""Phase 0 (combined dataset): audit HF source, merge, clean (ML-04), EDA (ML-05).

Decision 2026-12-23: combine both sources.
- source=hf     : Hugging Face 0xRafie/indonesian-gambling-multimodal-dataset
                  dataset.csv at revision 10483c397731af78bb4cb6ef4444bb3386c7e956
                  (text_caption, platform; images unused)
- source=upload : JudolGuardData.rar parts (text, teknik, template_id)

Unified schema: source, source_id, text, label, platform, teknik, template_id.
platform/teknik/template_id are analysis metadata, never model features.

Cleaning policy (docs plan/01 section 3, adapted):
- drop empty text / missing label (none found)
- cast label to int, assert {0,1}
- exact normalized-text duplicates, same label: keep first, log
- normalized duplicates with conflicting labels: majority label, drop ties
  (HF has 1 such group, 4 rows, 3x label 0 / 1x label 1)
Normalization for dedup only: NFKC, casefold, URL->URL, mention->USER,
collapse whitespace. This is not the model preprocessing profile.
"""
from __future__ import annotations

import hashlib
import json
import platform as py_platform
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HF_CSV = ROOT / "data" / "raw_hf" / "dataset.csv"
UPLOAD_DIR = ROOT / "data" / "raw"
OUT = ROOT / "outputs" / "phase0"
HF_REVISION = "10483c397731af78bb4cb6ef4444bb3386c7e956"


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold()
    s = re.sub(r"https?://\S+|www\.\S+", " url ", s)
    s = re.sub(r"@\w+", " user ", s)
    return re.sub(r"\s+", " ", s).strip()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_hf() -> pd.DataFrame:
    df = pd.read_csv(HF_CSV, dtype=str, keep_default_na=False)
    out = pd.DataFrame(
        {
            "source": "hf",
            "source_id": df["id"],
            "text": df["text_caption"],
            "label": df["label"].astype(float).astype(int),
            "platform": df["platform"],
            "teknik": None,
            "template_id": None,
        }
    )
    return out


def load_upload() -> pd.DataFrame:
    files = sorted(UPLOAD_DIR.glob("judolguard_part*.csv"))
    frames = []
    for f in files:
        d = pd.read_csv(f, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        d["_file"] = f.stem
        d["_row"] = range(1, len(d) + 1)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    return pd.DataFrame(
        {
            "source": "upload",
            "source_id": df["_file"] + ":" + df["_row"].astype(str),
            "text": df["text"],
            "label": df["label"].astype(int),
            "platform": None,
            "teknik": df["teknik"],
            "template_id": df["template_id"],
        }
    )


def audit_source(df: pd.DataFrame, name: str) -> dict:
    norm = df["text"].map(normalize_text)
    grouped = norm.groupby(norm)
    sizes = grouped.size()
    conflict = df.assign(_n=norm).groupby("_n")["label"].nunique()
    tokens = df["text"].str.casefold().str.findall(r"\b\w\w+\b")
    vocab = Counter(t for row in tokens for t in row)
    return {
        "source": name,
        "rows": int(len(df)),
        "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().sort_index().items()},
        "empty_text": int((df["text"].str.strip() == "").sum()),
        "exact_unique_text": int(df["text"].nunique()),
        "normalized_unique_text": int(norm.nunique()),
        "normalized_duplicate_extra_rows": int((sizes - 1).clip(lower=0).sum()),
        "normalized_conflicting_label_groups": int((conflict > 1).sum()),
        "text_len_chars_mean": round(float(df["text"].str.len().mean()), 1),
        "text_len_chars_median": float(df["text"].str.len().median()),
        "vocab_word2plus": len(vocab),
        "mean_tokens_per_text": round(float(tokens.str.len().mean()), 2),
    }


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    log: dict = {"raw_rows": int(len(df)), "removed": [], "by_source": {}}
    df = df.copy()
    df["_norm"] = df["text"].map(normalize_text)
    keep_idx: list[int] = []
    for (source, _norm), g in df.groupby(["source", "_norm"], sort=False):
        labels = g["label"].value_counts()
        majority = int(labels.index[0])
        tied = len(labels) > 1 and labels.iloc[0] == labels.iloc[1]
        if tied:
            reason = "conflicting_label_tie"
            chosen = g.iloc[0:0]
        else:
            chosen = g[g["label"] == majority].iloc[[0]]
            reason = None
        keep_idx.extend(chosen.index.tolist())
        for idx, row in g.iterrows():
            if idx in chosen.index:
                continue
            if row["label"] != majority:
                r = "conflicting_label_minority"
            elif tied:
                r = reason
            else:
                r = "normalized_duplicate_same_label"
            log["removed"].append(
                {"source": source, "source_id": row["source_id"], "label": int(row["label"]), "reason": r}
            )
    cleaned = df.loc[sorted(keep_idx)].drop(columns=["_norm"]).reset_index(drop=True)
    log["clean_rows"] = int(len(cleaned))
    log["removed_rows"] = int(len(df) - len(cleaned))
    log["removed_by_reason"] = dict(Counter(r["reason"] for r in log["removed"]))
    for source, g in df.groupby("source"):
        c = cleaned[cleaned["source"] == source]
        log["by_source"][source] = {
            "raw": int(len(g)),
            "clean": int(len(c)),
            "removed": int(len(g) - len(c)),
            "label_counts_clean": {str(k): int(v) for k, v in c["label"].value_counts().sort_index().items()},
        }
    assert log["raw_rows"] - log["removed_rows"] == log["clean_rows"]
    return cleaned, log


def eda(cleaned: pd.DataFrame, raw: pd.DataFrame) -> dict:
    def crosstab(a: str, b: str, frame: pd.DataFrame) -> dict:
        ct = pd.crosstab(frame[a], frame[b])
        return {str(i): {str(j): int(ct.loc[i, j]) for j in ct.columns} for i in ct.index}

    tokens = cleaned["text"].str.casefold().str.findall(r"\b\w\w+\b")
    stats = {
        "schema_version": 1,
        "exploratory_full_data": True,
        "note": "EDA on full cleaned data, exploratory only. Model vocabulary/IDF must be fit on train/CV folds only.",
        "n_raw": int(len(raw)),
        "n_clean": int(len(cleaned)),
        "label_counts": {str(k): int(v) for k, v in cleaned["label"].value_counts().sort_index().items()},
        "source_x_label": crosstab("source", "label", cleaned),
        "platform_x_label_hf_only": crosstab("platform", "label", cleaned[cleaned["source"] == "hf"]),
        "teknik_x_label_upload_only": crosstab("teknik", "label", cleaned[cleaned["source"] == "upload"]),
        "templates_upload_only": {
            "count": int(cleaned.loc[cleaned["source"] == "upload", "template_id"].nunique()),
            "rows_per_template_min": int(cleaned[cleaned["source"] == "upload"]["template_id"].value_counts().min()),
            "rows_per_template_max": int(cleaned[cleaned["source"] == "upload"]["template_id"].value_counts().max()),
        },
        "text_len_chars_by_source_label_median": {
            f"{s}/{l}": float(g["text"].str.len().median())
            for (s, l), g in cleaned.groupby(["source", "label"])
        },
        "mean_tokens_per_text_by_source": {
            s: round(float(tokens[cleaned["source"] == s].str.len().mean()), 2)
            for s in cleaned["source"].unique()
        },
    }
    return stats


def main() -> int:
    print(f"python {py_platform.python_version()} | pandas {pd.__version__}")
    hf, upload = load_hf(), load_upload()
    raw = pd.concat([hf, upload], ignore_index=True)
    overlap_norm = len(set(hf["text"].map(normalize_text)) & set(upload["text"].map(normalize_text)))
    combined_audit = {
        "schema_version": 1,
        "decision": "combine both sources (owner decision 2026-12-23)",
        "hf": {
            **audit_source(hf, "hf"),
            "dataset": "0xRafie/indonesian-gambling-multimodal-dataset",
            "revision": HF_REVISION,
            "file": "data/raw_hf/dataset.csv",
            "sha256": sha256(HF_CSV),
            "platform_counts": {str(k): int(v) for k, v in hf["platform"].value_counts().items()},
            "license_note": "Dataset card metadata says cc-by-nc-4.0 while README text says CC BY 4.0; cite both, academic use.",
        },
        "upload": audit_source(upload, "upload"),
        "cross_source_normalized_overlap": int(overlap_norm),
        "combined_raw_rows": int(len(raw)),
        "combined_raw_label_counts": {str(k): int(v) for k, v in raw["label"].value_counts().sort_index().items()},
    }
    cleaned, clean_log = clean(raw)
    stats = eda(cleaned, raw)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "combined_audit.json").write_text(json.dumps(combined_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "clean_log.json").write_text(json.dumps(clean_log, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "dataset_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    cleaned.to_csv(OUT / "cleaned_dataset.csv", index=False, encoding="utf-8")
    print(f"raw={len(raw)} clean={len(cleaned)} removed={clean_log['removed_rows']} {clean_log['removed_by_reason']}")
    print(f"by_source={clean_log['by_source']}")
    print(f"cross_source_overlap={overlap_norm}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
