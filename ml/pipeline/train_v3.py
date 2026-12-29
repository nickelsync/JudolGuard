"""Model v3 training, calibration, evaluation and artifact export.

Protocol (outputs/v3/LAPORAN_V3.md): training side only gets v2
augmentation + v3 hard-negative/hard-positive augmentation + a real
Indonesian comment subset (SmSA, CC BY-SA origin) as general negatives.
Original test reused as comparator. User examples never in training.
Platt calibration from out-of-fold scores. Threshold stays 0.
"""
from __future__ import annotations

import gzip
import hashlib
import math
import platform as py_platform
import re
import shutil
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from ml.pipeline.augment_v2 import build as build_v2, norm_key
from ml.pipeline.augment_v3 import build as build_v3
from ml.pipeline.export import preprocessing_block
from ml.pipeline.phase1 import load_clean, tfidf
from ml.pipeline.preprocess import preprocess, tokenize
from ml.pipeline.train_v2 import (
    calibration_metrics, load_json, make_candidate, metrics, save_json, sigmoid,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "v3"
ART = ROOT / "outputs" / "artifacts"
PUBLIC = ROOT / "public" / "artifacts"
EXT = ROOT / "data" / "external_v3"
SEED = 42
USER_LEET = "4YO M4IN D! MKDIR999"
USER_RELIGIOUS = "solat 5 waktu pahala pasti gacor"
SMSA_N = 3000


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def smsa_rows(exclude: set[str]):
    """Real Indonesian comments/reviews (SmSA) as general negatives.

    Source mirror kornwtp/smsa-ind-classification (MIT card) of SmSA
    (Purwarianti & Crisdayanti 2019, CC BY-SA 4.0 origin). Sentiment
    labels are discarded; every row is a non-promotion negative.
    Short texts (<=220 chars) sampled deterministically; dedup vs
    existing data and the original test split.
    """
    train_csv, val_csv = EXT / "smsa_subset.csv", EXT / "smsa_validation_subset.csv"
    if train_csv.exists() and val_csv.exists():
        tr = pd.read_csv(train_csv, dtype=str, keep_default_na=False)
        va = pd.read_csv(val_csv, dtype=str, keep_default_na=False)
        return tr, va, {"source": "cached_csv"}
    tr_raw = pd.read_parquet(EXT / "smsa_train.parquet")
    va_raw = pd.read_parquet(EXT / "smsa_validation.parquet")
    log = {"train_raw": len(tr_raw), "validation_raw": len(va_raw)}

    def clean(df, n=None):
        df = df[df["texts"].str.len().between(10, 220)].copy()
        df["key"] = df["texts"].map(norm_key)
        df = df[~df["key"].isin(exclude)].drop_duplicates("key")
        df = df.sample(frac=1.0, random_state=SEED)
        if n:
            df = df.head(n)
        return pd.DataFrame({"text": df["texts"].values, "label": 0,
                             "family": "smsa_real_negative",
                             "source": "smsa"})

    tr, va = clean(tr_raw, SMSA_N), clean(va_raw)
    va = va[~va["text"].map(norm_key).isin(set(tr["text"].map(norm_key)))]
    EXT.mkdir(parents=True, exist_ok=True)
    tr.to_csv(train_csv, index=False)
    va.to_csv(val_csv, index=False)
    log.update({"train_used": len(tr), "validation_used": len(va)})
    return tr, va, log


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_clean()
    split = load_json(ROOT / "outputs" / "phase1" / "split_indices.json")
    train = df.iloc[split["train_indices"]].reset_index(drop=True)
    test = df.iloc[split["test_indices"]].reset_index(drop=True)

    exclude = ({norm_key(t) for t in df["text"]}
               | {norm_key(USER_LEET), norm_key(USER_RELIGIOUS)})
    v2_aug_rows, v2_hold_rows, v2_log = build_v2(
        {norm_key(t) for t in test["text"]} | {norm_key(USER_LEET)})
    v3_aug_rows, v3_hold_rows, v3_log = build_v3(exclude)
    smsa_train, smsa_val, smsa_log = smsa_rows(exclude)

    all_train_texts = ([r["text"] for r in v2_aug_rows]
                       + [r["text"] for r in v3_aug_rows]
                       + smsa_train["text"].tolist())
    assert norm_key(USER_RELIGIOUS) not in {norm_key(t) for t in all_train_texts}
    assert norm_key(USER_LEET) not in {norm_key(t) for t in all_train_texts}
    assert all("mkdir999" not in norm_key(t) for t in all_train_texts)
    assert not ({norm_key(t) for t in all_train_texts}
                & {norm_key(t) for t in test["text"]})

    pd.DataFrame(v3_aug_rows).to_csv(OUT / "augmentation_v3_train.csv", index=False)
    pd.DataFrame(v3_hold_rows).to_csv(OUT / "holdout_v3.csv", index=False)
    save_json(OUT / "augmentation_v3_log.json", v3_log)
    print("v2aug", len(v2_aug_rows), "v3aug", len(v3_aug_rows),
          "smsa", len(smsa_train), "v3hold", len(v3_hold_rows), smsa_log)
    for k, v in v3_log["samples"].items():
        print(k, v[:3])

    def prep(texts):
        return pd.Series([preprocess(t, "P-full") for t in texts])

    parts = [
        (train["text"].tolist(), train["label"].to_numpy(), "orig"),
        ([r["text"] for r in v2_aug_rows],
         np.array([r["label"] for r in v2_aug_rows]), "v2aug"),
        ([r["text"] for r in v3_aug_rows],
         np.array([r["label"] for r in v3_aug_rows]), "v3aug"),
        (smsa_train["text"].tolist(),
         np.zeros(len(smsa_train), dtype=int), "smsa"),
    ]
    x_all = prep([t for texts, _, _ in parts for t in texts])
    y_all = np.concatenate([y for _, y, _ in parts])
    group = np.array([g for texts, _, g in parts for _ in texts])
    print("train total", len(x_all), Counter(y_all.tolist()),
          Counter(group.tolist()))

    x_test, y_test = prep(test["text"]), test["label"].to_numpy()
    v2_hold, v3_hold = pd.DataFrame(v2_hold_rows), pd.DataFrame(v3_hold_rows)
    x_v2h, y_v2h = prep(v2_hold["text"]), v2_hold["label"].to_numpy()
    x_v3h, y_v3h = prep(v3_hold["text"]), v3_hold["label"].to_numpy()
    x_smsa_val = prep(smsa_val["text"])
    examples = {"leet": USER_LEET, "religious": USER_RELIGIOUS}
    x_ex = {k: prep([v]) for k, v in examples.items()}

    # v2 reference: exact v2 recipe retrained (orig + v2 aug, word C=1).
    n_v2 = len(train) + len(v2_aug_rows)
    v2_pipe = Pipeline([("feats", tfidf("T2")),
                        ("clf", LinearSVC(C=1, class_weight="balanced",
                                          random_state=SEED))])
    v2_pipe.fit(x_all.iloc[:n_v2], y_all[:n_v2])
    old_model = load_json(PUBLIC / "model.json")
    va_, vb_ = old_model["calibration"]["a"], old_model["calibration"]["b"]

    def evaluate(pipe, label, a=None, b=None):
        def ex(k):
            s = float(pipe.decision_function(x_ex[k])[0])
            out = {"text": examples[k], "score": round(s, 4),
                   "label": int(s > 0)}
            if a is not None:
                out["probability"] = round(float(sigmoid(np.array([a * s + b]))[0]), 4)
            return out
        smsa_scores = pipe.decision_function(x_smsa_val)
        out = {
            "test_original": metrics(y_test, pipe.decision_function(x_test)),
            "holdout_v2_synthetic": metrics(y_v2h, pipe.decision_function(x_v2h)),
            "holdout_v3": metrics(y_v3h, pipe.decision_function(x_v3h)),
            "smsa_validation_fpr": round(float((smsa_scores > 0).mean()), 4),
            "smsa_validation_n": int(len(smsa_scores)),
            "examples": {k: ex(k) for k in examples},
        }
        per_source = {}
        scores_test = pipe.decision_function(x_test)
        for source, idx in test.groupby("source").groups.items():
            m = test.index.isin(idx)
            per_source[source] = metrics(y_test[m], scores_test[m])
        out["test_per_source"] = per_source
        print(label, "test", out["test_original"]["macro_f1"],
              "v2hold", out["holdout_v2_synthetic"]["macro_f1"],
              "v3hold", out["holdout_v3"]["macro_f1"],
              "smsaFPR", out["smsa_validation_fpr"],
              "leet", out["examples"]["leet"],
              "relig", out["examples"]["religious"])
        return out

    v2_eval = evaluate(v2_pipe, "v2-ref", va_, vb_)

    # Diagnosis of the religious false positive under v2 (contributions).
    diag = diagnose(old_model, USER_RELIGIOUS)
    print("diagnosis", diag)

    specs = [("word", 0.5, None, 1.0), ("word", 1.0, None, 1.0),
             ("word", 2.0, None, 1.0), ("word", 1.0, None, 0.5),
             ("word", 1.0, None, 2.0), ("word+char", 1.0, 0.5, 1.0)]
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    candidates = []
    for kind, c, w, aug_w in specs:
        weights = np.where(np.isin(group, ["v2aug", "v3aug"]), aug_w, 1.0)
        pipe = make_candidate(kind, c, w or 1.0)
        t0 = time.time()
        res = cross_validate(pipe, x_all, y_all, cv=cv,
                             scoring={"macro_f1": "f1_macro",
                                      "recall": "recall",
                                      "precision": "precision"},
                             params={"clf__sample_weight": weights})
        pipe.fit(x_all, y_all, clf__sample_weight=weights)
        feats = pipe.named_steps["feats"]
        vocab = (len(feats.get_feature_names_out()) if kind == "word" else
                 sum(len(t.get_feature_names_out())
                     for _, t in feats.transformer_list))
        ev = evaluate(pipe, f"{kind} C={c} w={w} augw={aug_w}")
        candidates.append({
            "features": kind, "C": c, "char_weight": w, "aug_weight": aug_w,
            "cv_macro_f1_mean": round(float(res["test_macro_f1"].mean()), 4),
            "cv_macro_f1_std": round(float(res["test_macro_f1"].std()), 4),
            "cv_recall_mean": round(float(res["test_recall"].mean()), 4),
            "cv_precision_mean": round(float(res["test_precision"].mean()), 4),
            "vocab_total": int(vocab),
            "wall_seconds": round(time.time() - t0, 1), **ev})
        print(" candidate", kind, c, w, aug_w,
              "cv", candidates[-1]["cv_macro_f1_mean"], "vocab", vocab)

    eligible = [r for r in candidates
                if r["test_original"]["macro_f1"] >= v2_eval["test_original"]["macro_f1"] - 0.003
                and r["examples"]["leet"]["label"] == 1
                and r["examples"]["religious"]["label"] == 0]
    assert eligible, "no candidate passes guards"
    best = max(eligible, key=lambda r: (
        round(r["cv_macro_f1_mean"] + r["holdout_v2_synthetic"]["macro_f1"]
              + r["holdout_v3"]["macro_f1"] - r["smsa_validation_fpr"], 4),
        -r["vocab_total"]))
    print("SELECTED", best["features"], best["C"], best["char_weight"],
          best["aug_weight"])
    kind, c, w, aug_w = (best["features"], best["C"],
                         best["char_weight"] or 1.0, best["aug_weight"])
    weights = np.where(np.isin(group, ["v2aug", "v3aug"]), aug_w, 1.0)
    final = make_candidate(kind, c, w)
    final.fit(x_all, y_all, clf__sample_weight=weights)

    oof = cross_val_predict(make_candidate(kind, c, w), x_all, y_all, cv=cv,
                            method="decision_function",
                            params={"clf__sample_weight": weights})
    platt = LogisticRegression(C=1.0, solver="lbfgs", random_state=SEED)
    platt.fit(oof.reshape(-1, 1), y_all)
    a, b = float(platt.coef_[0][0]), float(platt.intercept_[0])
    print("platt a,b", a, b)

    def prob_of(pipe, x):
        return sigmoid(a * pipe.decision_function(x) + b)

    v3_eval = evaluate(final, "v3-final", a, b)
    calib = {
        "method": "platt_sigmoid_on_oof_decision_scores", "a": a, "b": b,
        "trained_on": "out-of-fold scores of v3 training set (5-fold, seed 42)",
        "oof": calibration_metrics(y_all, sigmoid(a * oof + b)),
        "test_original": calibration_metrics(y_test, prob_of(final, x_test)),
        "holdout_v3": calibration_metrics(y_v3h, prob_of(final, x_v3h)),
    }
    results = {
        "schema_version": 1, "generated_at": now_iso(),
        "protocol": {
            "augmentation_train_only": True,
            "original_test_role": "reused as comparator, not a first blind evaluation",
            "user_examples_in_training": False,
            "cv": "StratifiedKFold(5, shuffle=True, random_state=42) on v3 train",
            "selection_guard": "test macro-F1 within 0.003 of v2, leet example "
                               "detected, religious example non-promotion",
            "threshold": 0.0,
        },
        "diagnosis_v2_religious": diag,
        "train_n": int(len(x_all)),
        "train_label_counts": {str(k): int(v) for k, v in Counter(y_all.tolist()).items()},
        "train_groups": {k: int(v) for k, v in Counter(group.tolist()).items()},
        "smsa": smsa_log,
        "v2": v2_eval, "candidates": candidates,
        "selected": {k: best[k] for k in ("features", "C", "char_weight",
                                          "aug_weight", "cv_macro_f1_mean",
                                          "cv_macro_f1_std", "vocab_total")},
        "v3": v3_eval, "calibration": calib,
    }
    save_json(OUT / "v3_results.json", results)
    export_artifacts(final, kind, c, w, aug_w, a, b, results, v3_log,
                     test, x_test)
    return 0


def diagnose(model: dict, text: str) -> dict:
    cleaned = preprocess(text, "P-full")
    toks = tokenize(cleaned)
    terms, idf = model["vectorizer"]["terms"], model["vectorizer"]["idf"]
    coef = model["classifier"]["coef"]
    idx = {t: i for i, t in enumerate(terms)}
    grams = toks + [f"{x} {y}" for x, y in zip(toks, toks[1:])]
    vals = {}
    for g in grams:
        if g in idx:
            vals[g] = vals.get(g, 0) + 1
    tfidf_vals = {g: (1 + math.log(n)) * idf[idx[g]] for g, n in vals.items()}
    norm = math.sqrt(sum(v * v for v in tfidf_vals.values())) or 1.0
    contrib = sorted(
        ({"term": g, "contribution": round(tfidf_vals[g] / norm * coef[idx[g]], 4),
          "coef": round(coef[idx[g]], 4)} for g in tfidf_vals),
        key=lambda r: -r["contribution"])
    score = sum(r["contribution"] for r in contrib) + model["classifier"]["intercept"]
    a, b = model["calibration"]["a"], model["calibration"]["b"]
    return {"text": text, "cleaned": cleaned, "tokens": toks,
            "oov": [t for t in toks if t not in idx],
            "contributions": contrib,
            "intercept": round(model["classifier"]["intercept"], 4),
            "score": round(score, 4),
            "probability": round(float(sigmoid(np.array([a * score + b]))[0]), 4)}


def export_artifacts(final, kind, c, w, aug_w, a, b, results, v3_log,
                     test, x_test):
    trained_at = now_iso()
    feats, clf = final.named_steps["feats"], final.named_steps["clf"]
    if kind == "word":
        word_vec, char_block = feats, None
    else:
        word_vec = dict(feats.transformer_list)["word"]
        cv_ = dict(feats.transformer_list)["char"]
        char_block = {"analyzer": "char_wb", "ngram_range": [3, 5],
                      "sublinear_tf": True, "use_idf": True,
                      "smooth_idf": True, "norm": "l2", "min_df": 2,
                      "max_features": 20000, "lowercase": False, "weight": w,
                      "terms": cv_.get_feature_names_out().tolist(),
                      "idf": [float(v) for v in cv_.idf_]}
    model = {
        "schema_version": 1, "model_name": "linear_svm",
        "model_version": "v3", "role": "deployed", "trained_at": trained_at,
        "params": {"C": c, "class_weight": "balanced", "features": kind,
                   "char_weight": w if kind != "word" else None,
                   "aug_weight": aug_w},
        "preprocessing": preprocessing_block(),
        "vectorizer": {"token_pattern": r"(?u)\b\w\w+\b", "ngram_range": [1, 2],
                       "sublinear_tf": True, "use_idf": True,
                       "smooth_idf": True, "norm": "l2", "min_df": 2,
                       "max_features": 30000, "lowercase": False,
                       "terms": word_vec.get_feature_names_out().tolist(),
                       "idf": [float(v) for v in word_vec.idf_],
                       "char_block": char_block},
        "classifier": {"type": "linear", "classes": [0, 1],
                       "coef": [float(v) for v in clf.coef_[0]],
                       "intercept": float(clf.intercept_[0]),
                       "decision_threshold": 0.0},
        "calibration": {"method": "platt_sigmoid", "a": a, "b": b,
                        "trained_on": "out-of-fold decision scores, v3 training set",
                        "note": "probability = sigmoid(a * model_score + b); "
                                "calibrated promotion probability, not accuracy"},
    }
    n_word = len(model["vectorizer"]["terms"])
    n_char = len(char_block["terms"]) if char_block else 0
    assert len(model["classifier"]["coef"]) == n_word + n_char

    old_golden = load_json(PUBLIC / "golden_tests.json")
    nb_model = load_json(PUBLIC / "nb_model.json")
    entries = []
    for e in old_golden["entries"]:
        cleaned = preprocess(e["text"], "P-full")
        score = float(final.decision_function([cleaned])[0])
        entries.append({
            **{k: e[k] for k in ("id", "origin", "source", "platform",
                                 "teknik", "true_label", "text",
                                 "nb_expected_score", "nb_expected_label")},
            "expected_cleaned": cleaned, "expected_tokens": tokenize(cleaned),
            "expected_score": score,
            "expected_probability": float(sigmoid(np.array([a * score + b]))[0]),
            "expected_label": int(score > 0)})
    golden = {**old_golden,
              "note": ("Held-out test texts + edge cases for Python<->TS parity. "
                       "expected_* from deployed model v3; nb_* from unchanged "
                       "v1 NB comparison model."),
              "model_version": "v3", "entries": entries}

    metrics_art = load_json(PUBLIC / "metrics.json")
    metrics_art["note"] = ("models[] = v1 Phase 2. v2 = 2026-12-27 retrain. "
                           "v3 = 2026-12-29 hard-negative retrain; original "
                           "test reused as comparator.")
    metrics_art["v3"] = {"model_version": "v3", "selected": results["selected"],
                         "train_n": results["train_n"],
                         "train_groups": results["train_groups"],
                         "v2": results["v2"], "v3": results["v3"],
                         "calibration": results["calibration"]}
    experiments_art = load_json(PUBLIC / "experiments.json")
    experiments_art["experiments"] = [
        e for e in experiments_art["experiments"]
        if e["id"] != "exp7_v3_hard_negative"] + [{
        "id": "exp7_v3_hard_negative",
        "title": "Model v3: hard negative religius/keseharian + komentar real SmSA",
        "question": "Apakah hard negative konteks legit + data real menurunkan "
                    "false positive tanpa merusak deteksi promosi?",
        "answers_rq": ["RQ4"], "protocol": results["protocol"],
        "rows": [{"config": f"{r['features']} C={r['C']} char_weight={r['char_weight']} aug_weight={r['aug_weight']}",
                  "model_name": "linear_svm",
                  "cv_macro_f1_mean": r["cv_macro_f1_mean"],
                  "cv_macro_f1_std": r["cv_macro_f1_std"],
                  "cv_recall_mean": r["cv_recall_mean"],
                  "synthetic_holdout_macro_f1": r["holdout_v3"]["macro_f1"],
                  "test_original_macro_f1": r["test_original"]["macro_f1"],
                  "vocab_total": r["vocab_total"]}
                 for r in results["candidates"]],
        "selection": results["selected"],
        "conclusion": "Lihat outputs/v3/LAPORAN_V3.md"}]
    dataset_art = load_json(PUBLIC / "dataset_stats.json")
    dataset_art["augmentation_v3"] = {
        "note": "v3 training-side only: hard-negative/hard-positive synthetic "
                "augmentation + SmSA real Indonesian comments as negatives. "
                "Original clean dataset counts unchanged.",
        **{k: v3_log[k] for k in ("augmentation_rows", "augmentation_per_class",
                                  "holdout_rows", "brand_policy",
                                  "train_seed", "holdout_seed")},
        "smsa_real_negatives": results["train_groups"].get("smsa"),
        "smsa_license": "SmSA CC BY-SA 4.0 origin (Purwarianti & Crisdayanti 2019), mirror kornwtp/smsa-ind-classification",
    }

    scores = final.decision_function(x_test)
    probs = sigmoid(a * scores + b)
    errors = []
    for i, (_, r) in enumerate(test.iterrows()):
        pred = int(scores[i] > 0)
        if pred != int(r["label"]):
            text = re.sub(r"https?://\S+|www\.\S+", "[URL]", r["text"], flags=re.I)
            text = re.sub(r"@\w+", "[USER]", text)[:160]
            errors.append({"kind": "false_positive" if pred == 1 else "false_negative",
                           "score": round(float(scores[i]), 4),
                           "probability": round(float(probs[i]), 4),
                           "source": r["source"], "platform": r["platform"] or None,
                           "teknik": r["teknik"] or None,
                           "true_label": int(r["label"]), "predicted_label": pred,
                           "text_masked_truncated": text})
    errors.sort(key=lambda e: -abs(e["score"]))
    fp = [e for e in errors if e["kind"] == "false_positive"]
    fn = [e for e in errors if e["kind"] == "false_negative"]
    error_art = {"schema_version": 1, "model_name": "linear_svm",
                 "model_version": "v3",
                 "note": "v3 errors on original test split (comparator).",
                 "false_positive_total": len(fp),
                 "false_negative_total": len(fn),
                 "top_errors": fp[:10] + fn[:10]}

    artifacts = {"model.json": model, "nb_model.json": nb_model,
                 "golden_tests.json": golden, "metrics.json": metrics_art,
                 "experiments.json": experiments_art,
                 "dataset_stats.json": dataset_art,
                 "error_analysis.json": error_art}
    ART.mkdir(parents=True, exist_ok=True)
    for name, obj in artifacts.items():
        save_json(ART / name, obj)
    sizes = {name: {"bytes": len((ART / name).read_bytes()),
                    "gzip_bytes": len(gzip.compress((ART / name).read_bytes(),
                                                    compresslevel=9))}
             for name in artifacts}
    detector_gz = sum(sizes[n]["gzip_bytes"] for n in
                      ("model.json", "metrics.json", "experiments.json",
                       "dataset_stats.json", "error_analysis.json"))
    manifest = load_json(PUBLIC / "manifest.json")
    manifest.update({
        "generated_at": now_iso(), "model_version": "v3",
        "deployed_params": model["params"],
        "tfidf": {"config": "T2+char_wb(3-5)" if char_block else "T2",
                  "ngram_range": [1, 2], "min_df": 2, "max_features": 30000,
                  "sublinear_tf": True, "vocab_size": n_word,
                  "char_vocab_size": n_char, "vocab_total": n_word + n_char},
        "calibration": model["calibration"],
        "augmentation_v3": dataset_art["augmentation_v3"],
        "sizes": sizes, "detector_gzip_bytes": detector_gz,
        "files": {name: {"sha256": hashlib.sha256((ART / name).read_bytes()).hexdigest(),
                         "bytes": sizes[name]["bytes"],
                         "gzip_bytes": sizes[name]["gzip_bytes"]}
                  for name in artifacts},
        "note": ("manifest.json tidak mencantumkan hash dirinya sendiri. "
                 "Model v3 (2026-12-29): hard-negative + SmSA real negatives "
                 "+ kalibrasi Platt. golden_tests.json hanya untuk parity test."),
    })
    manifest["environment"].update({
        "python": py_platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "node": (subprocess.run(["node", "--version"], capture_output=True,
                                text=True).stdout.strip().lstrip("v")
                 if shutil.which("node") else None)})
    save_json(ART / "manifest.json", manifest)
    for path in ART.glob("*.json"):
        shutil.copyfile(path, PUBLIC / path.name)
    print("artifacts exported; detector gz", detector_gz)
    results["artifact_sizes"] = sizes
    results["detector_gzip_bytes"] = detector_gz
    save_json(OUT / "v3_results.json", results)


if __name__ == "__main__":
    raise SystemExit(main())
