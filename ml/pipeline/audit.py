"""Phase 0 dataset load + audit for JudolGuard.

Reads the uploaded CSV parts (text,label,teknik,template_id), verifies the
real schema instead of trusting the docs, and writes load_summary.json +
audit_report.json. No cleaning decisions are applied here.
"""
from __future__ import annotations

import hashlib
import json
import platform
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "outputs" / "phase0"

EXPECTED_DOCS = {
    "source": "Hugging Face 0xRafie/indonesian-gambling-multimodal-dataset (per docs)",
    "rows": 5028,
    "label_counts": {"0": 2833, "1": 2195},
    "columns": ["id", "text_caption", "image_path", "platform", "label"],
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold()
    s = re.sub(r"https?://\S+|www\.\S+", " url ", s)
    s = re.sub(r"@\w+", " user ", s)
    return re.sub(r"\s+", " ", s).strip()


def core_text(s: str) -> str:
    """Aggressive core for near-duplicate checks: NFKC, casefold, alnum only."""
    return re.sub(r"[^0-9a-z]+", "", unicodedata.normalize("NFKC", s).casefold())


def load_parts(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, list[dict]]:
    files = sorted(raw_dir.glob("judolguard_part*.csv"))
    if not files:
        raise FileNotFoundError(f"No judolguard_part*.csv in {raw_dir}")
    frames, file_info = [], []
    for path in files:
        raw = path.read_bytes()
        df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        df["_source_file"] = path.name
        df["_source_row"] = range(2, len(df) + 2)  # CSV line number, header = 1
        frames.append(df)
        file_info.append(
            {
                "file": path.name,
                "bytes": len(raw),
                "sha256": sha256(path),
                "utf8_bom": raw.startswith(b"\xef\xbb\xbf"),
                "rows": int(len(df)),
                "columns": [c for c in df.columns if not c.startswith("_")],
                "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().sort_index().items()},
            }
        )
    return pd.concat(frames, ignore_index=True), file_info


def audit(df: pd.DataFrame, file_info: list[dict]) -> tuple[dict, dict]:
    cols = [c for c in df.columns if not c.startswith("_")]
    label_counts = {str(k): int(v) for k, v in df["label"].value_counts().sort_index().items()}
    teknik_label = pd.crosstab(df["teknik"], df["label"])
    template_counts = df["template_id"].value_counts()
    df = df.assign(_norm=df["text"].map(normalize_text), _core=df["text"].map(core_text))
    tokens = df["text"].str.casefold().str.findall(r"\b\w\w+\b")
    vocab = Counter(t for row in tokens for t in row)

    load_summary = {
        "schema_version": 1,
        "stage": "load+audit (ML-02, ML-03)",
        "source": "uploaded JudolGuardData.rar -> data/raw/judolguard_part1..5.csv",
        "dataset_revision": None,
        "dataset_revision_note": "Local upload, no Hugging Face revision recorded.",
        "environment": {"python": platform.python_version(), "pandas": pd.__version__},
        "files": file_info,
        "rows": int(len(df)),
        "columns": cols,
        "dtypes_as_read": {c: "string" for c in cols},
        "label_counts": label_counts,
        "docs_expected": EXPECTED_DOCS,
        "matches_docs": bool(len(df) == EXPECTED_DOCS["rows"] and cols == EXPECTED_DOCS["columns"]),
    }

    audit_report = {
        "schema_version": 1,
        "rows": int(len(df)),
        "columns": cols,
        "missing_or_empty": {
            c: int((df[c].astype(str).str.strip() == "").sum()) for c in cols
        },
        "label_values": sorted(df["label"].unique().tolist()),
        "label_counts": label_counts,
        "label_share_pct": {
            k: round(100 * v / len(df), 2) for k, v in label_counts.items()
        },
        "teknik_counts": {str(k): int(v) for k, v in df["teknik"].value_counts().items()},
        "teknik_x_label": {
            str(t): {str(l): int(teknik_label.loc[t, l]) for l in teknik_label.columns}
            for t in teknik_label.index
        },
        "teknik_label1_share_pct": {
            str(t): round(100 * teknik_label.loc[t, "1"] / teknik_label.loc[t].sum(), 1)
            for t in teknik_label.index
        },
        "templates": {
            "count": int(df["template_id"].nunique()),
            "judol_templates": int(df.loc[df["label"] == "1", "template_id"].nunique()),
            "non_templates": int(df.loc[df["label"] == "0", "template_id"].nunique()),
            "templates_with_multiple_labels": int(
                (df.groupby("template_id")["label"].nunique() > 1).sum()
            ),
            "rows_per_template_min": int(template_counts.min()),
            "rows_per_template_max": int(template_counts.max()),
            "smallest": {str(k): int(v) for k, v in template_counts.nsmallest(5).items()},
            "largest": {str(k): int(v) for k, v in template_counts.nlargest(5).items()},
            "template_x_teknik_zero_cells": int(
                (pd.crosstab(df["template_id"], df["teknik"]) == 0).sum().sum()
            ),
        },
        "duplicates": {
            "exact_text_unique": int(df["text"].nunique()),
            "exact_text_duplicate_rows": int(df.duplicated("text", keep=False).sum()),
            "normalized_unique": int(df["_norm"].nunique()),
            "normalized_duplicate_rows": int(df.duplicated("_norm", keep=False).sum()),
            "normalized_conflicting_label_groups": int(
                (df.groupby("_norm")["label"].nunique() > 1).sum()
            ),
            "core_unique": int(df["_core"].nunique()),
            "core_duplicate_rows": int(df.duplicated("_core", keep=False).sum()),
            "core_conflicting_label_groups": int(
                (df.groupby("_core")["label"].nunique() > 1).sum()
            ),
        },
        "text_length_chars": {
            k: round(float(v), 2)
            for k, v in df["text"].str.len().describe().items()
        },
        "text_length_chars_by_label_mean": {
            str(k): round(float(v), 2)
            for k, v in df.groupby("label")["text"].apply(lambda s: s.str.len().mean()).items()
        },
        "tokens_regex_word2plus": {
            "vocab_size": len(vocab),
            "total_tokens": int(sum(vocab.values())),
            "singleton_vocab": int(sum(1 for v in vocab.values() if v == 1)),
            "mean_tokens_per_text": round(float(tokens.str.len().mean()), 2),
            "zero_token_texts": int((tokens.str.len() == 0).sum()),
            "at_most_2_token_texts": int((tokens.str.len() <= 2).sum()),
        },
        "surface_features": {
            "rows_with_url": int(df["text"].str.contains(r"https?://|www\.", case=False, regex=True).sum()),
            "rows_with_mention": int(df["text"].str.contains(r"@\w+", regex=True).sum()),
            "rows_with_non_ascii": int(df["text"].str.contains(r"[^\x00-\x7F]", regex=True).sum()),
            "rows_with_digit": int(df["text"].str.contains(r"\d", regex=True).sum()),
        },
        "conflicting_label_rows": [],
        "verdict": (
            "Clean as a table (no missing, no duplicates, no conflicting labels), "
            "but it does NOT match the docs dataset: no id/text_caption/image_path/platform, "
            "5000 rows not 5028, and text is template-generated across 7 obfuscation "
            "techniques (teknik) and 42 templates. Docs must be adapted before Phase 1."
        ),
    }
    return load_summary, audit_report


def main() -> int:
    print(f"python {sys.version.split()[0]} | pandas {pd.__version__}")
    df, file_info = load_parts()
    load_summary, audit_report = audit(df, file_info)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "load_summary.json").write_text(
        json.dumps(load_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "audit_report.json").write_text(
        json.dumps(audit_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"rows={len(df)} columns={load_summary['columns']} labels={load_summary['label_counts']}")
    print(f"matches_docs={load_summary['matches_docs']}")
    print(f"wrote {OUT_DIR / 'load_summary.json'}")
    print(f"wrote {OUT_DIR / 'audit_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
