"""Phase 3: model export + artifact contract (EX-01..EX-08).

Retrains the selected Linear SVM (C=1, class_weight=balanced) and the
runner-up Multinomial NB (tuned params from Phase 2) on the full train split
with TF-IDF T2 + P-full preprocessing, exactly as ML-13, and exports JSON
artifacts per TECHSTACK section 6. No model/params/split changes; the test
set is only sampled for golden parity texts, never re-evaluated for selection.

EX-04 (tree/ensemble/KNN exporters) is N/A: D-005 only requires exporters for
models that could be deployed, and the selected Linear SVM is trivially
deployable. See outputs/phase3/PHASE3_REPORT.md.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import platform as py_platform
import re
import shutil
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from ml.pipeline.phase1 import load_clean, tfidf
from ml.pipeline.preprocess import (
    HOMOGLYPH_MAP,
    LEET_MAP,
    PROFILES,
    SLANG_MAP,
    STOPWORDS,
    preprocess,
    tokenize,
)

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "outputs" / "artifacts"
PUBLIC = ROOT / "public" / "artifacts"
PHASE3 = ROOT / "outputs" / "phase3"
SEED = 42
HF_REVISION = "10483c397731af78bb4cb6ef4444bb3386c7e956"
PROFILE = "P-full"
TFIDF_CFG = "T2"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


# ------------------------------------------------------------------ blocks
def preprocessing_block() -> dict:
    """EX-05: everything TS needs to rebuild the cleaned string."""
    return {
        "profile": PROFILE,
        "steps": PROFILES[PROFILE],
        "url_token": "url",
        "mention_token": "user",
        "homoglyph_map": dict(sorted(HOMOGLYPH_MAP.items())),
        "leet_map": dict(sorted(LEET_MAP.items())),
        "normalization_map": dict(sorted(SLANG_MAP.items())),
        "stopwords": sorted(STOPWORDS),
        "stem_map": None,
    }


def vectorizer_block(vec) -> dict:
    terms = vec.get_feature_names_out().tolist()
    return {
        "token_pattern": r"(?u)\b\w\w+\b",
        "ngram_range": [1, 2],
        "sublinear_tf": True,
        "use_idf": True,
        "smooth_idf": True,
        "norm": "l2",
        "min_df": 2,
        "max_features": 30000,
        "lowercase": False,
        "terms": terms,
        "idf": [float(v) for v in vec.idf_],
    }


def train_models():
    df = load_clean()
    split = load_json(ROOT / "outputs" / "phase1" / "split_indices.json")
    train_idx = np.array(split["train_indices"])
    test_idx = np.array(split["test_indices"])
    train = df.iloc[train_idx].reset_index(drop=True)
    test = df.iloc[test_idx].reset_index(drop=True)
    x_train = train["text"].map(lambda t: preprocess(t, PROFILE))
    y_train = train["label"].to_numpy()

    selection = load_json(ROOT / "outputs" / "phase2" / "selection.json")
    assert selection["selected_model"] == "linear_svm"
    assert selection["selected_params"] == {"C": 1, "class_weight": "balanced"}
    exp5 = load_json(ROOT / "outputs" / "phase2" / "exp5.json")
    nb_params = next(m["best_params"] for m in exp5["models"]
                     if m["model_name"] == "multinomial_nb")

    svm_pipe = Pipeline([("tfidf", tfidf(TFIDF_CFG)),
                         ("clf", LinearSVC(C=1, class_weight="balanced",
                                           random_state=SEED))])
    svm_pipe.fit(x_train, y_train)
    nb_pipe = Pipeline([("tfidf", tfidf(TFIDF_CFG)),
                        ("clf", MultinomialNB(**nb_params))])
    nb_pipe.fit(x_train, y_train)
    return df, train, test, svm_pipe, nb_pipe, nb_params, selection


def model_artifact(svm_pipe, trained_at: str) -> dict:
    vec, clf = svm_pipe.named_steps["tfidf"], svm_pipe.named_steps["clf"]
    assert clf.classes_.tolist() == [0, 1]
    return {
        "schema_version": 1,
        "model_name": "linear_svm",
        "role": "deployed",
        "trained_at": trained_at,
        "params": {"C": 1, "class_weight": "balanced"},
        "preprocessing": preprocessing_block(),
        "vectorizer": vectorizer_block(vec),
        "classifier": {
            "type": "linear",
            "classes": [0, 1],
            "coef": [float(v) for v in clf.coef_[0]],
            "intercept": float(clf.intercept_[0]),
            "decision_threshold": 0.0,
        },
        "calibration": None,
    }


def nb_artifact(nb_pipe, nb_params: dict, trained_at: str) -> dict:
    vec, clf = nb_pipe.named_steps["tfidf"], nb_pipe.named_steps["clf"]
    assert clf.classes_.tolist() == [0, 1]
    return {
        "schema_version": 1,
        "model_name": "multinomial_nb",
        "role": "comparison_only_not_deployed",
        "trained_at": trained_at,
        "params": nb_params,
        "preprocessing": preprocessing_block(),
        "vectorizer": vectorizer_block(vec),
        "classifier": {
            "type": "multinomial_nb",
            "classes": [0, 1],
            "class_log_prior": [float(v) for v in clf.class_log_prior_],
            "feature_log_prob": [[float(v) for v in row]
                                 for row in clf.feature_log_prob_],
            "decision_threshold": 0.0,
        },
        "calibration": None,
    }


# ------------------------------------------------------- numpy recomputation
def tfidf_from_json(model: dict, cleaned_texts: list[str]) -> np.ndarray:
    """Rebuild TF-IDF rows from the exported JSON only (EX-02/EX-03 check)."""
    terms = model["vectorizer"]["terms"]
    idf = np.asarray(model["vectorizer"]["idf"], dtype=np.float64)
    index = {t: i for i, t in enumerate(terms)}
    rows = np.zeros((len(cleaned_texts), len(terms)), dtype=np.float64)
    for r, cleaned in enumerate(cleaned_texts):
        tokens = tokenize(cleaned)
        grams = tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
        counts = Counter(index[g] for g in grams if g in index)
        for i, c in counts.items():
            rows[r, i] = (1.0 + np.log(c)) * idf[i]  # sublinear tf
        norm = np.linalg.norm(rows[r])
        if norm > 0:
            rows[r] /= norm
    return rows


def verify_recompute(model: dict, nb_model: dict, svm_pipe, nb_pipe,
                     sample_cleaned: list[str]) -> dict:
    x = tfidf_from_json(model, sample_cleaned)
    coef = np.asarray(model["classifier"]["coef"])
    scores_json = x @ coef + model["classifier"]["intercept"]
    scores_sk = svm_pipe.decision_function(sample_cleaned)
    svm_diff = float(np.max(np.abs(scores_json - scores_sk)))

    x_nb = tfidf_from_json(nb_model, sample_cleaned)
    clp = np.asarray(nb_model["classifier"]["class_log_prior"])
    flp = np.asarray(nb_model["classifier"]["feature_log_prob"])
    log_odds_json = (clp[1] - clp[0]) + x_nb @ (flp[1] - flp[0])
    log_proba = nb_pipe.predict_log_proba(sample_cleaned)
    log_odds_sk = log_proba[:, 1] - log_proba[:, 0]
    nb_diff = float(np.max(np.abs(log_odds_json - log_odds_sk)))

    vocab_same = (model["vectorizer"]["terms"] == nb_model["vectorizer"]["terms"]
                  and model["vectorizer"]["idf"] == nb_model["vectorizer"]["idf"])
    assert svm_diff <= 1e-9, f"SVM recompute diff {svm_diff}"
    assert nb_diff <= 1e-9, f"NB recompute diff {nb_diff}"
    return {
        "sample_n": len(sample_cleaned),
        "svm_max_abs_diff": svm_diff,
        "nb_log_odds_max_abs_diff": nb_diff,
        "vocab_and_idf_identical_between_models": bool(vocab_same),
        "vocab_size": len(model["vectorizer"]["terms"]),
    }


# ------------------------------------------------------------------ golden
EDGE_CASES = [
    ("empty", ""),
    ("whitespace_only", "   \n\t  "),
    ("emoji_only", "😀😀😀🔥🔥"),
    ("url_only", "https://contoh.example/daftar?ref=abc123"),
    ("www_url_only", "www.contoh.example/promo"),
    ("very_long", " ".join(["promo bonus member baru deposit kecil menang besar"] * 120)),
    ("mixed_case", "MoDaL KeCiL MeNaNg BeSaR HaRi InI"),
    ("repeated_tokens", "menang menang menang menang menang"),
    ("homoglyph", "mоdаl kеcil mеnаng bеsаr"),  # Cyrillic lookalikes
    ("leet", "m0d4l k3c1l m3n4ng b35ar 53r1u5"),
    ("separator_dots", "m.o.d.a.l k_e_c_i_l s-l-o-t"),
    ("separator_spaced", "s l o t g a c o r hari ini"),
    ("font_unicode", "𝐦𝐨𝐝𝐚𝐥 𝐤𝐞𝐜𝐢𝐥 𝐦𝐞𝐧𝐚𝐧𝐠"),
    ("html_tags", "<b>promo</b> &amp; <i>bonus</i> member"),
    ("mention", "@pengguna123 halo apa kabar hari ini"),
    ("stopwords_only", "yang dan di ke dari ini itu dengan untuk"),
    ("single_chars", "a b c d e f g"),
    ("amounts", "deposit 100rb bonus 50jt modal 25 ribu"),
    ("negation_kept", "tidak akan bermain judi karena merugikan"),
    ("punctuation_only", "!!! ??? ... ,,, ;;;"),
    ("emoji_mixed_text", "🔥🔥 gacor parah 🔥 modal receh jadi sultan 💸💸"),
    ("brand_trailing_digits", "daftar di contoh88 sekarang juga"),
]


def build_golden(test: pd.DataFrame, svm_pipe, nb_pipe) -> dict:
    """EX-06: stratified held-out test texts + edge cases.

    Golden texts come from the test split ONLY for Python<->TS parity;
    they are not used for evaluation or model selection (that happened
    once in ML-13).
    """
    rng_parts = []
    hf = test[test["source"] == "hf"]
    for (_, _), cell in hf.groupby(["platform", "label"]):
        rng_parts.append(cell.sample(n=min(30, len(cell)), random_state=SEED))
    up = test[test["source"] == "upload"]
    for (_, _), cell in up.groupby(["teknik", "label"]):
        rng_parts.append(cell.sample(n=min(13, len(cell)), random_state=SEED))
    sample = pd.concat(rng_parts).sort_values(["source", "source_id"])

    entries = []
    for _, r in sample.iterrows():
        entries.append({
            "id": f"test-{r['source']}-{r['source_id']}",
            "origin": "held_out_test",
            "source": r["source"],
            "platform": r["platform"] or None,
            "teknik": r["teknik"] or None,
            "true_label": int(r["label"]),
            "text": r["text"],
        })
    for name, text in EDGE_CASES:
        entries.append({
            "id": f"edge-{name}",
            "origin": "edge_case",
            "source": None, "platform": None, "teknik": None,
            "true_label": None,
            "text": text,
        })

    cleaned = [preprocess(e["text"], PROFILE) for e in entries]
    svm_scores = svm_pipe.decision_function(cleaned)
    nb_log_proba = nb_pipe.predict_log_proba(cleaned)
    for e, c, s, lp in zip(entries, cleaned, svm_scores, nb_log_proba):
        e["expected_cleaned"] = c
        e["expected_tokens"] = tokenize(c)
        e["expected_score"] = float(s)
        e["expected_label"] = int(s > 0.0)
        e["nb_expected_score"] = float(lp[1] - lp[0])
        e["nb_expected_label"] = int(lp[1] - lp[0] > 0.0)

    held = [e for e in entries if e["origin"] == "held_out_test"]
    return {
        "schema_version": 1,
        "note": ("Held-out test texts sampled stratified (source x label x "
                 "platform/teknik, seed 42) for Python<->TypeScript parity "
                 "only; not used for evaluation or model selection. "
                 "expected_score is the Linear SVM decision_function; "
                 "nb_expected_score is the NB log-odds."),
        "model_name": "linear_svm",
        "n_total": len(entries),
        "n_held_out": len(held),
        "n_edge_cases": len(entries) - len(held),
        "held_out_by_source_label": {
            f"{s}/{l}": sum(1 for e in held if e["source"] == s and e["true_label"] == l)
            for s in ("hf", "upload") for l in (0, 1)
        },
        "held_out_platforms_hf": sorted({e["platform"] for e in held if e["platform"]}),
        "held_out_teknik_upload": sorted({e["teknik"] for e in held if e["teknik"]}),
        "entries": entries,
    }


# ------------------------------------------------------- derived artifacts
def build_metrics() -> dict:
    final = load_json(ROOT / "outputs" / "phase2" / "metrics.json")
    exp5 = load_json(ROOT / "outputs" / "phase2" / "exp5.json")
    cv = {m["model_name"]: m for m in exp5["models"]}
    models = []
    for m in final["models"]:
        c = cv[m["model_name"]]
        models.append({
            "model_name": m["model_name"],
            "params": m["params"],
            "preprocessing_profile": final["profile"],
            "tfidf": {"config": final["tfidf"], "ngram_range": [1, 2]},
            "cv": {"macro_f1_mean": c["cv_macro_f1_mean"],
                   "macro_f1_std": c["cv_macro_f1_std"],
                   "recall_mean": c["cv_recall_mean"]},
            "test": {"accuracy": m["accuracy"], "precision": m["precision"],
                     "recall": m["recall"], "f1": m["f1"],
                     "macro_f1": m["macro_f1"], "pr_auc": m["pr_auc"]},
            "macro_f1_ci95": m["macro_f1_ci95"],
            "confusion_matrix": m["confusion_matrix"],
            "train_seconds": m["train_seconds"],
            "predict_ms_per_text": m["predict_ms_per_text"],
            "per_source_test": m["per_source_test"],
        })
    return {
        "schema_version": 1,
        "note": "Copied unchanged from Phase 2 outputs (ML-12 CV, ML-13 single test evaluation).",
        "test_size": final["test_n"],
        "train_size": final["train_n"],
        "combo": final["combo"],
        "selected_model": final["selected_model"],
        "cv_ranking": final["cv_ranking"],
        "test_ranking": final["test_ranking"],
        "models": models,
    }


def build_experiments() -> dict:
    baseline = load_json(ROOT / "outputs" / "phase1" / "baseline_cv.json")
    exp23 = load_json(ROOT / "outputs" / "phase2" / "exp23.json")
    exp4 = load_json(ROOT / "outputs" / "phase2" / "exp4.json")
    exp5 = load_json(ROOT / "outputs" / "phase2" / "exp5.json")
    selection = load_json(ROOT / "outputs" / "phase2" / "selection.json")
    protocol_cv = {"split": "80/20 stratified label x source",
                   "cv": "StratifiedKFold(5, shuffle=True, random_state=42)",
                   "seed": SEED, "evaluated_on": "train only"}

    def combo_rows():
        rows = []
        for combo, block in exp23["combos"].items():
            for m in block["models"]:
                rows.append({"config": combo, "tfidf": block["tfidf"],
                             "profile": block["profile"],
                             "model_name": m["model_name"],
                             "cv_macro_f1_mean": m["cv_macro_f1_mean"],
                             "cv_macro_f1_std": m["cv_macro_f1_std"],
                             "cv_recall_mean": m["cv_recall_mean"],
                             "per_source_cv": m["per_source_cv"]})
        return rows

    return {
        "schema_version": 1,
        "note": "Copied unchanged from Phase 1-2 outputs; no numbers recomputed.",
        "experiments": [
            {
                "id": "exp1_baseline",
                "title": "Baseline enam algoritma (parameter default, P-min + TF-IDF T2)",
                "question": "Algoritma mana yang unggul sebagai baseline?",
                "answers_rq": ["RQ2"],
                "protocol": protocol_cv,
                "rows": [{"config": "P-min+T2", "model_name": m["model_name"],
                          "cv_macro_f1_mean": m["cv_macro_f1_mean"],
                          "cv_macro_f1_std": m["cv_macro_f1_std"],
                          "cv_recall_mean": m["cv_recall_mean"],
                          "per_source_cv": m["per_source_cv"]}
                         for m in baseline["models"]],
            },
            {
                "id": "exp2_tfidf",
                "title": "TF-IDF unigram vs unigram+bigram (faktorial dengan Exp 3)",
                "question": "Apakah bigram membantu dibanding unigram saja?",
                "answers_rq": ["RQ3"],
                "protocol": protocol_cv,
                "rows": combo_rows(),
                "summary": exp23["summary"],
                "paired_comparisons": exp23["paired_comparisons"],
                "conclusion": exp23["selection_reason"],
            },
            {
                "id": "exp3_preprocessing",
                "title": "Preprocessing P-min vs P-full (faktorial dengan Exp 2)",
                "question": "Apakah normalisasi obfuscation P-full membantu?",
                "answers_rq": ["RQ3"],
                "protocol": protocol_cv,
                "rows": combo_rows(),
                "summary": exp23["summary"],
                "paired_comparisons": exp23["paired_comparisons"],
                "conclusion": exp23["selection_reason"],
            },
            {
                "id": "exp4_holdouts",
                "title": "Generalization holdouts (platform, teknik, template, source transfer)",
                "question": "Seberapa jauh model generalisasi ke distribusi yang belum dilihat?",
                "answers_rq": ["RQ4"],
                "protocol": {"seed": SEED, "model_name": exp4["model_name"],
                             "params": exp4["params"], "combo": exp4["combo"],
                             "note": exp4["note"]},
                "rows": [{"config": name, **sc}
                         for name, sc in exp4["scenarios"].items()],
            },
            {
                "id": "exp5_tuning",
                "title": "Hyperparameter tuning enam algoritma (T2 + P-full)",
                "question": "Konfigurasi dan model mana yang dipilih untuk deploy?",
                "answers_rq": ["RQ2"],
                "protocol": protocol_cv,
                "rows": [{"config": "T2+P-full", "model_name": m["model_name"],
                          "search": m["search"], "n_candidates": m["n_candidates"],
                          "best_params": m["best_params"],
                          "cv_macro_f1_mean": m["cv_macro_f1_mean"],
                          "cv_macro_f1_std": m["cv_macro_f1_std"],
                          "cv_recall_mean": m["cv_recall_mean"]}
                         for m in exp5["models"]],
                "selection": selection,
            },
        ],
    }


def build_dataset_stats(df: pd.DataFrame) -> dict:
    stats = load_json(ROOT / "outputs" / "phase0" / "dataset_stats.json")
    audit = load_json(ROOT / "outputs" / "phase0" / "combined_audit.json")
    clean_log = load_json(ROOT / "outputs" / "phase0" / "clean_log.json")
    bins = [0, 25, 50, 100, 200, 400, 800, 1600, float("inf")]
    labels = ["0-24", "25-49", "50-99", "100-199", "200-399", "400-799",
              "800-1599", "1600+"]
    hist = {}
    for source, group in df.groupby("source"):
        counts, _ = np.histogram(group["text"].str.len(), bins=bins)
        hist[source] = {lab: int(c) for lab, c in zip(labels, counts)}
    hist_by_label = {}
    for label, group in df.groupby("label"):
        counts, _ = np.histogram(group["text"].str.len(), bins=bins)
        hist_by_label[str(label)] = {lab: int(c)
                                     for lab, c in zip(labels, counts)}
    # Phase 5 (CF-05): masked sample rows for the Dataset Explorer, capped
    # well under the RULES §5.6 limit of 50. Deterministic stratified pick
    # (source x label, seed 42); URLs/mentions masked, text truncated.
    def mask(s: str) -> str:
        s = re.sub(r"https?://\S+|www\.\S+", "[URL]", s, flags=re.IGNORECASE)
        s = re.sub(r"@\w+", "[USER]", s)
        return s[:160]

    sample_rows = []
    for (source, label), cell in df.groupby(["source", "label"]):
        picked = cell.sample(n=min(6, len(cell)), random_state=SEED)
        for _, r in picked.iterrows():
            sample_rows.append({
                "source": source,
                "label": int(label),
                "platform": r["platform"] or None,
                "teknik": r["teknik"] or None,
                "text_masked_truncated": mask(r["text"]),
            })
    top_terms = {}
    for label, group in df.groupby("label"):
        counter: Counter = Counter()
        for text in group["text"]:
            counter.update(tokenize(preprocess(text, PROFILE)))
        top_terms[str(label)] = [{"term": t, "count": int(c)}
                                 for t, c in counter.most_common(30)]
    return {
        **stats,
        "dataset": {
            "sources": [
                f"hf:0xRafie/indonesian-gambling-multimodal-dataset@{HF_REVISION}",
                "upload:JudolGuardData",
            ],
            "license_note": audit["hf"]["license_note"],
            "attribution": "Ekaputra (2026), academic use",
            "disclaimer": ("Gabungan caption asli (HF) dan teks template-generated "
                           "dengan obfuscation (upload); angka gabungan tidak "
                           "mengklaim generalisasi dunia nyata."),
        },
        "quality_audit": {
            "clean_log": {k: clean_log[k] for k in
                          ("raw_rows", "removed", "clean_rows", "removed_by_reason")},
            "hf": {k: audit["hf"][k] for k in
                   ("rows", "empty_text", "exact_unique_text",
                    "normalized_unique_text", "normalized_duplicate_extra_rows",
                    "normalized_conflicting_label_groups")},
            "upload": {k: audit["upload"][k] for k in
                       ("rows", "empty_text", "exact_unique_text",
                        "normalized_unique_text", "normalized_duplicate_extra_rows",
                        "normalized_conflicting_label_groups")},
        },
        "text_len_chars_histogram": {"bins": labels, "by_source": hist,
                                     "by_label": hist_by_label},
        "sample_rows": sample_rows,
        "sample_rows_note": ("Deterministic stratified sample (source x "
                             "label, seed 42), URLs/mentions masked, "
                             "truncated to 160 chars; display only."),
        "top_terms_by_label": {
            "note": "Unigram setelah P-full, full cleaned data, exploratory only.",
            "by_label": top_terms,
        },
    }


# ------------------------------------------------------------- validation
def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(f"artifact validation failed: {msg}")


def validate_artifact(name: str, obj: dict) -> None:
    """EX-01 Python side; mirrors src/lib/artifacts/schema.ts."""
    _require(obj.get("schema_version") == 1, f"{name}: schema_version != 1")
    if name in ("model.json", "nb_model.json"):
        vec, clf, pre = obj["vectorizer"], obj["classifier"], obj["preprocessing"]
        _require(len(vec["terms"]) == len(vec["idf"]), f"{name}: terms/idf misaligned")
        _require(len(set(vec["terms"])) == len(vec["terms"]), f"{name}: duplicate terms")
        _require(all(isinstance(v, float) for v in vec["idf"]), f"{name}: idf not float")
        _require(pre["profile"] == PROFILE and pre["steps"], f"{name}: preprocessing")
        if clf["type"] == "linear":
            _require(len(clf["coef"]) == len(vec["terms"]), f"{name}: coef misaligned")
            _require(isinstance(clf["intercept"], float), f"{name}: intercept")
        else:
            _require(len(clf["class_log_prior"]) == 2, f"{name}: class_log_prior")
            _require(len(clf["feature_log_prob"]) == 2
                     and all(len(r) == len(vec["terms"])
                             for r in clf["feature_log_prob"]),
                     f"{name}: feature_log_prob shape")
    elif name == "golden_tests.json":
        _require(obj["n_total"] == len(obj["entries"]) >= 300, "golden: n")
        for e in obj["entries"]:
            _require(isinstance(e["text"], str)
                     and isinstance(e["expected_cleaned"], str)
                     and isinstance(e["expected_tokens"], list)
                     and isinstance(e["expected_score"], float)
                     and e["expected_label"] in (0, 1), f"golden entry {e['id']}")
    elif name == "metrics.json":
        _require(len(obj["models"]) == 6, "metrics: six models")
        for m in obj["models"]:
            _require(0 <= m["test"]["macro_f1"] <= 1, "metrics: macro_f1 range")
    elif name == "experiments.json":
        _require([e["id"] for e in obj["experiments"]] ==
                 ["exp1_baseline", "exp2_tfidf", "exp3_preprocessing",
                  "exp4_holdouts", "exp5_tuning"], "experiments: ids")
    elif name == "dataset_stats.json":
        _require(obj["n_clean"] == 9628 and obj["n_raw"] == 10028, "dataset_stats: n")
        _require(len(obj.get("sample_rows", [])) <= 50,
                 "dataset_stats: sample_rows cap 50 (RULES 5.6)")
    elif name == "manifest.json":
        _require(obj["deployed_model"] == "linear_svm", "manifest: deployed")
        _require(bool(obj["files"]), "manifest: files empty")
    elif name == "error_analysis.json":
        _require("top_errors" in obj, "error_analysis: top_errors")


# ------------------------------------------------------------------- main
def node_version() -> str | None:
    exe = shutil.which("node")
    if not exe:
        return None
    try:
        return subprocess.run([exe, "--version"], capture_output=True,
                              text=True, timeout=10).stdout.strip().lstrip("v")
    except Exception:
        return None


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(stage: str = "export") -> int:
    if stage == "export-report":
        write_report()
        print("report regenerated from existing artifacts + parity results")
        return 0

    trained_at = now_iso()
    df, train, test, svm_pipe, nb_pipe, nb_params, selection = train_models()
    model = model_artifact(svm_pipe, trained_at)
    nb_model = nb_artifact(nb_pipe, nb_params, trained_at)
    golden = build_golden(test, svm_pipe, nb_pipe)

    sample_cleaned = [e["expected_cleaned"] for e in golden["entries"][:50]]
    verification = verify_recompute(model, nb_model, svm_pipe, nb_pipe, sample_cleaned)
    print("recompute verification:", verification)

    artifacts = {
        "model.json": model,
        "nb_model.json": nb_model,
        "golden_tests.json": golden,
        "metrics.json": build_metrics(),
        "experiments.json": build_experiments(),
        "dataset_stats.json": build_dataset_stats(df),
        "error_analysis.json": load_json(ROOT / "outputs" / "phase2" / "error_analysis.json"),
    }
    ART.mkdir(parents=True, exist_ok=True)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    for name, obj in artifacts.items():
        validate_artifact(name, obj)
        save_json(ART / name, obj)

    # EX-08 size check (gzip level 9, as served by static hosts).
    sizes = {}
    for name in artifacts:
        raw = (ART / name).read_bytes()
        sizes[name] = {"bytes": len(raw),
                       "gzip_bytes": len(gzip.compress(raw, compresslevel=9))}
    detector_files = ["model.json", "metrics.json", "experiments.json",
                      "dataset_stats.json", "error_analysis.json"]
    detector_gz = sum(sizes[n]["gzip_bytes"] for n in detector_files)
    assert detector_gz < 5 * 1024 * 1024, f"detector artifacts {detector_gz} gz >= 5MB"

    manifest = {
        "schema_version": 1,
        "generated_at": now_iso(),
        "dataset": {
            "sources": [
                f"hf:0xRafie/indonesian-gambling-multimodal-dataset@{HF_REVISION}",
                "upload:JudolGuardData",
            ],
            "hf_revision": HF_REVISION,
            "n_raw": 10028,
            "n_clean": 9628,
            "label_counts_clean": {"0": 5759, "1": 3869},
            "source_x_label_clean": {"hf": {"0": 2759, "1": 1869},
                                     "upload": {"0": 3000, "1": 2000}},
            "license_note": "HF cc-by-nc-4.0 metadata / CC BY 4.0 README text; cite both, academic use, attribution Ekaputra (2026)",
        },
        "deployed_model": "linear_svm",
        "deployed_params": {"C": 1, "class_weight": "balanced"},
        "comparison_model": {"model_name": "multinomial_nb", "params": nb_params,
                             "file": "nb_model.json", "deployed": False},
        "preprocessing_profile": PROFILE,
        "tfidf": {"config": TFIDF_CFG, "ngram_range": [1, 2], "min_df": 2,
                  "max_features": 30000, "sublinear_tf": True,
                  "vocab_size": verification["vocab_size"]},
        "selection_rule": " ".join(selection["steps"]),
        "environment": {
            "python": py_platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "node": node_version(),
            "seed": SEED,
        },
        "verification": verification,
        "sizes": sizes,
        "detector_gzip_bytes": detector_gz,
        "files": {name: {"sha256": sha256_of(ART / name),
                         "bytes": sizes[name]["bytes"],
                         "gzip_bytes": sizes[name]["gzip_bytes"]}
                  for name in artifacts},
        "note": ("manifest.json tidak mencantumkan hash dirinya sendiri. "
                 "golden_tests.json hanya untuk parity test, tidak dikirim ke UI. "
                 "test_scores.json (P2) belum dibuat."),
    }
    validate_artifact("manifest.json", manifest)
    save_json(ART / "manifest.json", manifest)

    for path in ART.glob("*.json"):
        shutil.copyfile(path, PUBLIC / path.name)
        assert sha256_of(path) == sha256_of(PUBLIC / path.name)
    # Hash check against manifest after copy.
    for name, info in manifest["files"].items():
        assert sha256_of(ART / name) == info["sha256"] == sha256_of(PUBLIC / name)

    PHASE3.mkdir(parents=True, exist_ok=True)
    save_json(PHASE3 / "export_summary.json", {
        "schema_version": 1, "generated_at": manifest["generated_at"],
        "verification": verification, "sizes": sizes,
        "detector_gzip_bytes": detector_gz,
        "golden": {k: golden[k] for k in ("n_total", "n_held_out", "n_edge_cases",
                                          "held_out_by_source_label",
                                          "held_out_platforms_hf",
                                          "held_out_teknik_upload")},
    })
    write_report()
    print(f"artifacts -> {ART} and {PUBLIC}")
    for name, s in sizes.items():
        print(f"  {name}: {s['bytes']} B raw, {s['gzip_bytes']} B gz")
    print(f"detector total gz: {detector_gz} B (<5MB OK, no pruning)")
    return 0


def write_report() -> None:
    summary = load_json(PHASE3 / "export_summary.json")
    manifest = load_json(ART / "manifest.json")
    parity_path = PHASE3 / "parity_results.json"
    parity = load_json(parity_path) if parity_path.exists() else None
    v, sizes, g = summary["verification"], summary["sizes"], summary["golden"]

    def kb(n: int) -> str:
        return f"{n / 1024:.1f} KB"

    size_rows = "\n".join(
        f"| `{name}` | {kb(s['bytes'])} | {kb(s['gzip_bytes'])} |"
        for name, s in sizes.items())
    if parity:
        parity_block = f"""- Golden entries: **{parity['n']}** ({g['n_held_out']} held-out test + {g['n_edge_cases']} edge cases)
- Label match SVM: **{parity['svm_label_match']}/{parity['n']} ({parity['svm_label_match_pct']}%)**
- Cleaned string identik: **{parity['cleaned_match']}/{parity['n']}**
- Tokens identik: **{parity['tokens_match']}/{parity['n']}**
- Max |score diff| SVM: **{parity['svm_max_score_diff']:.3e}** (target ≤ 1e-5)
- Label match NB: **{parity['nb_label_match']}/{parity['n']}**, max |log-odds diff| **{parity['nb_max_score_diff']:.3e}**
- Semua artefak lolos zod schema (`src/lib/artifacts/schema.ts`) dan validator Python.
- Cara jalan: `npm test` (vitest, `tests/parity.test.ts`) membaca `public/artifacts/`."""
    else:
        parity_block = "_Parity TS belum dijalankan saat laporan ini dibuat; jalankan `npm test` lalu `python -m ml.pipeline.run --stage export-report`._"

    report = f"""# JudolGuard Phase 3 — Model Export & Parity (EX-01–EX-08)

Dihasilkan {manifest['generated_at']} oleh `ml/pipeline/export.py`
(stage `export`). Model tidak berubah dari Phase 2: **Linear SVM
C=1, class_weight=balanced**, TF-IDF T2 (uni+bigram, min_df=2, sublinear,
max_features 30000, vocab aktual {v['vocab_size']}), preprocessing **P-full**.
Retrain deterministik di full train (7.702 baris, seed 42), persis ML-13.
Test set hanya disampel untuk teks golden parity, bukan evaluasi/seleksi ulang.

## Artefak

Semua di `outputs/artifacts/` dengan salinan identik (hash sama) di
`public/artifacts/`. Setiap file `schema_version: 1` sesuai kontrak
TECHSTACK §6.

| File | Raw | Gzip |
|---|---:|---:|
{size_rows}

Total artefak Detector (model + metrics + experiments + dataset_stats +
error_analysis): **{kb(summary['detector_gzip_bytes'])} gz**, jauh di bawah
budget 5 MB — **tidak perlu pruning vocab** (EX-08), jadi metrik dan golden
tidak berubah. `nb_model.json` adalah model pembanding (bukan deployed),
`golden_tests.json` hanya untuk parity test. `test_scores.json` (P2) belum
dibuat.

Isi pokok:

- `model.json` — preprocessing block lengkap (EX-05: steps, url/mention
  token, homoglyph map, leet map, normalization/slang map, stopwords,
  `stem_map: null`), vectorizer (`terms`/`idf` dense sejajar indeks),
  classifier linear (`coef`/`intercept`, threshold 0).
- `nb_model.json` — NB tuned (alpha={manifest['comparison_model']['params']['alpha']},
  fit_prior={str(manifest['comparison_model']['params']['fit_prior']).lower()}),
  `class_log_prior` + `feature_log_prob` 2×V; skor = log-odds.
- `metrics.json` / `experiments.json` / `dataset_stats.json` /
  `error_analysis.json` — disalin/dirapikan dari output Phase 0–2 tanpa
  mengubah angka.
- `manifest.json` — versi python/sklearn/xgboost/node, revisi dataset HF
  `{HF_REVISION}`, ringkasan dataset gabungan, model terpilih + aturan
  seleksi, timestamp, SHA-256 + ukuran tiap file (terverifikasi cocok;
  manifest tidak meng-hash dirinya sendiri).

## Verifikasi Python (EX-02, EX-03)

Recompute NumPy murni dari JSON yang diekspor, {v['sample_n']} teks golden:

- SVM: max |decision_function − recompute| = **{v['svm_max_abs_diff']:.3e}** (≤ 1e-9 ✓)
- NB: max |log-odds predict_log_proba − recompute| = **{v['nb_log_odds_max_abs_diff']:.3e}** (≤ 1e-9 ✓)
- Vocab + idf SVM dan NB identik: **{str(v['vocab_and_idf_identical_between_models']).lower()}**

## Golden tests (EX-06)

{g['n_total']} entri: {g['n_held_out']} held-out dari test set, stratified
source×label×platform/teknik (seed 42) — HF {g['held_out_by_source_label']['hf/0']} label 0 /
{g['held_out_by_source_label']['hf/1']} label 1, upload {g['held_out_by_source_label']['upload/0']} /
{g['held_out_by_source_label']['upload/1']}; platform HF: {', '.join(g['held_out_platforms_hf'])};
teknik upload: {', '.join(g['held_out_teknik_upload'])} — plus {g['n_edge_cases']} edge cases
(empty, emoji-only, URL-only, very long, mixed case, repeated tokens,
homoglyph, leet, pemisah, font unicode, HTML, mention, stopwords-only,
amounts, negation, dll). Tiap entri menyimpan teks mentah, expected cleaned,
tokens, skor, dan label dari pipeline Python.

## Parity Python ↔ TypeScript (EX-01, EX-05)

Implementasi TS murni tanpa dependensi runtime di `src/lib/nlp/preprocess.ts`
dan `src/lib/nlp/predict.ts`; skema zod di `src/lib/artifacts/schema.ts`
(zod hanya untuk validasi artefak saat load, bukan inferensi).

{parity_block}

## EX-04 — N/A

Tree/ensemble/KNN exporter **tidak dibangun** dan memang tidak disyaratkan:
D-005 hanya mewajibkan exporter untuk model yang mungkin di-deploy, dan
model terpilih Linear SVM ter-deploy trivially sebagai vektor koefisien.
Random Forest/XGBoost/Decision Tree/KNN kalah di seleksi Phase 2, jadi
exporter-nya tidak punya konsumen. Ditandai N/A di task file, bukan dicentang
seolah dikerjakan.

## Cara rerun

```bash
.venv/bin/python -m ml.pipeline.run --stage export   # artefak + laporan
npm test                                             # parity + zod (vitest)
.venv/bin/python -m ml.pipeline.run --stage export-report  # segarkan laporan dgn hasil parity
```

Catatan: rerun `export` memperbarui `trained_at`/`generated_at` dan hash
manifest; bobot model deterministik (seed 42) sehingga skor golden tidak
berubah.
"""
    PHASE3.mkdir(parents=True, exist_ok=True)
    (PHASE3 / "PHASE3_REPORT.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
