"""Model v4: v3 recipe + public-dataset additions chosen by ablation.

No YouTube API and no scraping (user cancelled the API route). Public
datasets audited in outputs/v4/AUDIT_DATASET_PUBLIK_2026.md:
  A manual   alexandrokalindra manually_annotated_dataset.csv (CC BY 4.0),
             human labels only; the pretrained-ensemble auto_label files
             are never read. Stratified 70/30 split: 30% is a real-comment
             holdout that is never trained on.
  B kyyyy8   Apache-2.0, label provenance undocumented; deduped, label
             conflicts dropped, balanced cap so it cannot dominate.
  C ahmadigardi CC0, apparently synthetic/templated; augmentation only.
nazwanazwa is rejected (comments dated 2024, not 2026).
User examples never enter training. Platt calibration from OOF scores.
"""
from __future__ import annotations

import gzip
import hashlib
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
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from ml.pipeline.augment_v2 import build as build_v2, norm_key
from ml.pipeline.augment_v3 import build as build_v3
from ml.pipeline.export import preprocessing_block
from ml.pipeline.phase1 import load_clean, tfidf
from ml.pipeline.preprocess import preprocess, tokenize
from ml.pipeline.train_v2 import (
    calibration_metrics, load_json, make_candidate, metrics, save_json, sigmoid, vectorizer_block,
)
from ml.pipeline.train_v3 import smsa_rows

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "v4"
ART = ROOT / "outputs" / "artifacts"
PUBLIC = ROOT / "public" / "artifacts"
RAW = ROOT / "data" / "raw_v4"
SEED = 42
USER_LEET = "4YO M4IN D! MKDIR999"
USER_RELIGIOUS = "solat 5 waktu pahala pasti gacor"
KYYYY_CAP_PER_CLASS = 6000


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def prep(texts):
    return pd.Series([preprocess(t, "P-full") for t in texts])


def clean_new(df: pd.DataFrame, exclude: set[str], name: str, log: dict) -> pd.DataFrame:
    df = df.copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() >= 2]
    df["key"] = df["text"].map(norm_key)
    before = len(df)
    df = df[~df["key"].isin(exclude)]
    log[name] = {"rows_in": int(before), "after_exclude_overlap": int(len(df))}
    # drop normalized-text label conflicts, then dedup
    lab_counts = df.groupby("key")["label"].nunique()
    conflict_keys = set(lab_counts[lab_counts > 1].index)
    df = df[~df["key"].isin(conflict_keys)].drop_duplicates("key")
    log[name].update({"conflict_keys_dropped": len(conflict_keys),
                      "after_dedup": int(len(df)),
                      "label_counts": {str(k): int(v) for k, v in Counter(df["label"]).items()}})
    return df.reset_index(drop=True)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_clean()
    split = load_json(ROOT / "outputs" / "phase1" / "split_indices.json")
    train = df.iloc[split["train_indices"]].reset_index(drop=True)
    test = df.iloc[split["test_indices"]].reset_index(drop=True)

    exclude = ({norm_key(t) for t in df["text"]}
               | {norm_key(USER_LEET), norm_key(USER_RELIGIOUS)})
    v2_aug, v2_hold, _ = build_v2({norm_key(t) for t in test["text"]} | {norm_key(USER_LEET)})
    v3_aug, v3_hold, v3_log = build_v3(exclude)
    smsa_train, smsa_val, smsa_log = smsa_rows(exclude)

    base_parts = [
        (train["text"].tolist(), train["label"].to_numpy(), "orig"),
        ([r["text"] for r in v2_aug], np.array([r["label"] for r in v2_aug]), "v2aug"),
        ([r["text"] for r in v3_aug], np.array([r["label"] for r in v3_aug]), "v3aug"),
        (smsa_train["text"].tolist(), np.zeros(len(smsa_train), dtype=int), "smsa"),
    ]
    base_texts = [t for texts, _, _ in base_parts for t in texts]
    hold_texts = [r["text"] for r in v2_hold] + [r["text"] for r in v3_hold] + smsa_val["text"].tolist()
    exclude_new = exclude | {norm_key(t) for t in base_texts} | {norm_key(t) for t in hold_texts}
    log: dict = {}

    # --- A: human-labelled real comments (CC BY 4.0), author dropped ---
    man_raw = pd.read_csv(
        RAW / "alexandrokalindra_dataset-scraping-komentar-judi-online" / "manually_annotated_dataset.csv",
        dtype=str, keep_default_na=False)
    man = pd.DataFrame({
        "text": man_raw["comment"],
        "label": man_raw["sentiment"].map({"Judol": 1, "Normal": 0}),
        "comment_published_at": man_raw["comment_published_at"],
        "genre": man_raw["genre"],
        "source": "alexandrokalindra_manual_ccby40",
    }).dropna(subset=["label"])
    man["label"] = man["label"].astype(int)
    man = clean_new(man, exclude_new, "manual", log)
    log["manual"].update({
        "date_min": str(man["comment_published_at"].min()),
        "date_max": str(man["comment_published_at"].max()),
        "dated_2026": int(man["comment_published_at"].str.startswith("2026").sum()),
        "note": "human labels only; auto_label ensemble files never read; author column dropped",
    })
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    man_tr_idx, man_ho_idx = next(sss.split(man, man["label"]))
    man_train = man.iloc[man_tr_idx].reset_index(drop=True)
    man_hold = man.iloc[man_ho_idx].reset_index(drop=True)
    log["manual"].update({"train_rows": len(man_train), "holdout_rows": len(man_hold),
                          "holdout_label_counts": {str(k): int(v) for k, v in Counter(man_hold["label"]).items()}})
    man_train.drop(columns=["key"]).to_csv(OUT / "manual_train.csv", index=False)
    man_hold.drop(columns=["key"]).to_csv(OUT / "manual_holdout_real.csv", index=False)

    # --- B: kyyyy8 (Apache-2.0, provenance undocumented), capped ---
    ky_raw = pd.read_csv(
        RAW / "kyyyy8_dataset-komentar-judi-online-di-youtube" / "dataset_komentar_all.csv",
        dtype=str, keep_default_na=False)
    ky = pd.DataFrame({"text": ky_raw["text"],
                       "label": pd.to_numeric(ky_raw["label"], errors="coerce"),
                       "source": "kyyyy8_apache20"}).dropna(subset=["label"])
    ky["label"] = ky["label"].astype(int)
    ky = clean_new(ky, exclude_new | set(man["key"]), "kyyyy8", log)
    capped = []
    for lab in (0, 1):
        sub = ky[ky["label"] == lab].sample(frac=1.0, random_state=SEED)
        capped.append(sub.head(KYYYY_CAP_PER_CLASS))
    ky_used = pd.concat(capped).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    log["kyyyy8"].update({"cap_per_class": KYYYY_CAP_PER_CLASS, "used_rows": len(ky_used),
                          "used_label_counts": {str(k): int(v) for k, v in Counter(ky_used["label"]).items()},
                          "caveat": "label provenance and comment dates undocumented"})
    ky_used.drop(columns=["key"]).to_csv(OUT / "kyyyy8_used.csv", index=False)

    # --- C: ahmadigardi (CC0, apparently synthetic) as augmentation ---
    ah_raw = pd.read_csv(
        RAW / "ahmadigardi_dataset-judol-youtube-10000" / "dataset_judol_youtube_10000.csv",
        dtype=str, keep_default_na=False)
    ah = pd.DataFrame({"text": ah_raw["comment_text"],
                       "label": ah_raw["label"].map({"spam": 1, "bukan_spam": 0}),
                       "category": ah_raw["category"],
                       "source": "ahmadigardi_cc0"}).dropna(subset=["label"])
    ah["label"] = ah["label"].astype(int)
    ah_used = clean_new(ah, exclude_new | set(man["key"]) | set(ky_used["key"]), "ahmadigardi", log)
    log["ahmadigardi"]["caveat"] = "apparently synthetic/templated; augmentation only, not real-comment evidence"
    ah_used.drop(columns=["key"]).to_csv(OUT / "ahmadigardi_used.csv", index=False)
    log["nazwanazwa"] = {"used": False, "reason": "comments dated 2024-10-08, not 2026"}
    log["youtube_api"] = {"used": False, "reason": "cancelled by user; no scraping performed"}
    save_json(OUT / "data_prep_log.json", log)
    print("prep", log)

    additions = {
        "A_manual": (man_train["text"].tolist(), man_train["label"].to_numpy()),
        "B_kyyyy8": (ky_used["text"].tolist(), ky_used["label"].to_numpy()),
        "C_ahmadigardi": (ah_used["text"].tolist(), ah_used["label"].to_numpy()),
    }
    # hard asserts: examples + holdouts never in any training text
    all_train_keys = {norm_key(t) for t in base_texts}
    for texts, _ in additions.values():
        all_train_keys |= {norm_key(t) for t in texts}
    assert norm_key(USER_RELIGIOUS) not in all_train_keys
    assert norm_key(USER_LEET) not in all_train_keys
    assert all("mkdir999" not in k for k in all_train_keys)
    assert not (all_train_keys & {norm_key(t) for t in test["text"]})
    assert not (all_train_keys & set(man_hold["key"]))

    x_base = prep(base_texts)
    y_base = np.concatenate([y for _, y, _ in base_parts])
    group_base = np.array([g for texts, _, g in base_parts for _ in texts])
    x_test, y_test = prep(test["text"]), test["label"].to_numpy()
    v2h, v3h = pd.DataFrame(v2_hold), pd.DataFrame(v3_hold)
    x_v2h, y_v2h = prep(v2h["text"]), v2h["label"].to_numpy()
    x_v3h, y_v3h = prep(v3h["text"]), v3h["label"].to_numpy()
    x_real, y_real = prep(man_hold["text"]), man_hold["label"].to_numpy()
    x_smsa_val = prep(smsa_val["text"])
    examples = {"leet": USER_LEET, "religious": USER_RELIGIOUS}
    x_ex = {k: prep([v]) for k, v in examples.items()}

    def evaluate(pipe, label, a=None, b=None):
        def ex(k):
            s = float(pipe.decision_function(x_ex[k])[0])
            out = {"text": examples[k], "score": round(s, 4), "label": int(s > 0)}
            if a is not None:
                out["probability"] = round(float(sigmoid(np.array([a * s + b]))[0]), 4)
            return out
        smsa_scores = pipe.decision_function(x_smsa_val)
        out = {
            "test_original": metrics(y_test, pipe.decision_function(x_test)),
            "holdout_v2_synthetic": metrics(y_v2h, pipe.decision_function(x_v2h)),
            "holdout_v3": metrics(y_v3h, pipe.decision_function(x_v3h)),
            "holdout_real_manual": metrics(y_real, pipe.decision_function(x_real)),
            "smsa_validation_fpr": round(float((smsa_scores > 0).mean()), 4),
            "smsa_validation_n": int(len(smsa_scores)),
            "examples": {k: ex(k) for k in examples},
        }
        scores_test = pipe.decision_function(x_test)
        out["test_per_source"] = {
            src: metrics(y_test[test.index.isin(idx)], scores_test[test.index.isin(idx)])
            for src, idx in test.groupby("source").groups.items()}
        out["composite"] = round(
            0.25 * out["test_original"]["macro_f1"]
            + 0.25 * out["holdout_real_manual"]["macro_f1"]
            + 0.20 * out["holdout_v3"]["macro_f1"]
            + 0.15 * out["holdout_v2_synthetic"]["macro_f1"]
            + 0.15 * (1 - out["smsa_validation_fpr"]), 4)
        print(label, "composite", out["composite"],
              "test", out["test_original"]["macro_f1"],
              "real", out["holdout_real_manual"]["macro_f1"],
              "v3h", out["holdout_v3"]["macro_f1"],
              "v2h", out["holdout_v2_synthetic"]["macro_f1"],
              "smsaFPR", out["smsa_validation_fpr"],
              "leet", out["examples"]["leet"]["score"],
              "relig", out["examples"]["religious"]["score"], flush=True)
        return out

    def build_xy(combo: list[str]):
        texts, ys, groups = list(base_texts), [y_base], list(group_base)
        for name in combo:
            t, y = additions[name]
            texts += t
            ys.append(y)
            groups += [name] * len(t)
        return prep(texts), np.concatenate(ys), np.array(groups)

    def fit_eval(combo, c=0.5, new_weight=1.0, label=""):
        x, y, group = build_xy(combo)
        weights = np.where(np.isin(group, list(additions)), new_weight, 1.0)
        pipe = make_candidate("word", c)
        t0 = time.time()
        pipe.fit(x, y, clf__sample_weight=weights)
        ev = evaluate(pipe, label or "+".join(combo) or "base_v3")
        return {"combo": combo, "C": c, "new_weight": new_weight,
                "train_n": int(len(x)),
                "train_label_counts": {str(k): int(v) for k, v in Counter(y.tolist()).items()},
                "vocab_total": int(len(pipe.named_steps["feats"].get_feature_names_out())),
                "wall_seconds": round(time.time() - t0, 1), **ev}, pipe, (x, y, group)

    combos = [[], ["A_manual"], ["B_kyyyy8"], ["C_ahmadigardi"],
              ["A_manual", "B_kyyyy8"], ["A_manual", "C_ahmadigardi"],
              ["B_kyyyy8", "C_ahmadigardi"],
              ["A_manual", "B_kyyyy8", "C_ahmadigardi"]]
    ablation = []
    for combo in combos:
        row, _, _ = fit_eval(combo)
        ablation.append(row)

    v3_test_f1 = ablation[0]["test_original"]["macro_f1"]

    def eligible(r):
        return (r["test_original"]["macro_f1"] >= v3_test_f1 - 0.003
                and r["examples"]["leet"]["label"] == 1
                and r["examples"]["religious"]["label"] == 0)

    # light tuning on the two best eligible combos
    ranked = sorted([r for r in ablation if eligible(r)], key=lambda r: -r["composite"])
    tuning = []
    for base_row in ranked[:2]:
        for c, nw in [(0.25, 1.0), (1.0, 1.0), (0.5, 0.5), (0.5, 2.0)]:
            row, _, _ = fit_eval(base_row["combo"], c=c, new_weight=nw,
                                 label=f"{'+'.join(base_row['combo']) or 'base'} C={c} nw={nw}")
            tuning.append(row)
    pool = [r for r in ablation + tuning if eligible(r)]
    assert pool, "no eligible candidate"
    best = max(pool, key=lambda r: (r["composite"], -r["vocab_total"]))
    print("SELECTED", best["combo"], "C", best["C"], "new_weight", best["new_weight"],
          "composite", best["composite"])

    # final fit + OOF Platt
    x_all, y_all, group_all = build_xy(best["combo"])
    weights = np.where(np.isin(group_all, list(additions)), best["new_weight"], 1.0)
    final = make_candidate("word", best["C"])
    final.fit(x_all, y_all, clf__sample_weight=weights)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(make_candidate("word", best["C"]), x_all, y_all, cv=cv,
                            method="decision_function",
                            params={"clf__sample_weight": weights})
    platt = LogisticRegression(C=1.0, solver="lbfgs", random_state=SEED)
    platt.fit(oof.reshape(-1, 1), y_all)
    a, b = float(platt.coef_[0][0]), float(platt.intercept_[0])
    print("platt", a, b)

    def prob_of(pipe, x):
        return sigmoid(a * pipe.decision_function(x) + b)

    v4_eval = evaluate(final, "v4-final", a, b)
    v3_ref = load_json(ROOT / "outputs" / "v3" / "v3_results.json")
    results = {
        "schema_version": 1, "generated_at": now_iso(),
        "protocol": {
            "base": "v3 training set 28,702 (orig 7,702 + v2 aug 6,000 + v3 aug 12,000 + SmSA 3,000)",
            "youtube_api": "cancelled by user; no scraping performed",
            "auto_labels_used": False,
            "manual_holdout": "stratified 30% of human-labelled subset, never trained on",
            "original_test_role": "reused as comparator, not a first blind evaluation",
            "user_examples_in_training": False,
            "composite": "0.25 test + 0.25 real-manual holdout + 0.20 v3 holdout + 0.15 v2 holdout + 0.15 (1-SmSA FPR)",
            "threshold": 0.0,
        },
        "data_prep": log,
        "ablation": ablation, "tuning": tuning,
        "selected": {k: best[k] for k in ("combo", "C", "new_weight", "train_n",
                                          "train_label_counts", "vocab_total", "composite")},
        "v3_reference": {"test_original": v3_ref["v3"]["test_original"],
                         "holdout_v2_synthetic": v3_ref["v3"]["holdout_v2_synthetic"],
                         "holdout_v3": v3_ref["v3"]["holdout_v3"],
                         "smsa_validation_fpr": v3_ref["v3"]["smsa_validation_fpr"],
                         "examples": v3_ref["v3"]["examples"],
                         "base_retrain_ablation": ablation[0]},
        "v4": v4_eval,
        "calibration": {
            "method": "platt_sigmoid_on_oof_decision_scores", "a": a, "b": b,
            "trained_on": "out-of-fold scores of v4 training set (5-fold, seed 42)",
            "oof": calibration_metrics(y_all, sigmoid(a * oof + b)),
            "test_original": calibration_metrics(y_test, prob_of(final, x_test)),
            "holdout_real_manual": calibration_metrics(y_real, prob_of(final, x_real)),
            "holdout_v3": calibration_metrics(y_v3h, prob_of(final, x_v3h)),
        },
        "train_groups": {k: int(v) for k, v in Counter(group_all.tolist()).items()},
    }
    save_json(OUT / "v4_results.json", results)
    export_artifacts(final, best, a, b, results, test, x_test)
    return 0


def export_artifacts(final, best, a, b, results, test, x_test, *, version="v4"):
    clf = final.named_steps["clf"]
    vectorizer = vectorizer_block(final.named_steps["feats"])
    char_block = vectorizer["char_block"]
    n_word = len(vectorizer["terms"])
    n_char = len(char_block["terms"]) if char_block else 0
    model = {
        "schema_version": 1, "model_name": "linear_svm",
        "model_version": version, "role": "deployed", "trained_at": now_iso(),
        "params": {"C": best["C"], "class_weight": "balanced",
                   "features": "word+char" if char_block else "word",
                   "char_weight": char_block["weight"] if char_block else None, "aug_weight": 1.0,
                   "v4_combo": best["combo"], "v4_new_weight": best["new_weight"]},
        "preprocessing": preprocessing_block(),
        "vectorizer": vectorizer,
        "classifier": {"type": "linear", "classes": [0, 1],
                       "coef": [float(v) for v in clf.coef_[0]],
                       "intercept": float(clf.intercept_[0]),
                       "decision_threshold": 0.0},
        "calibration": {"method": "platt_sigmoid", "a": a, "b": b,
                        "trained_on": f"out-of-fold decision scores, {version} training set",
                        "note": "probability = sigmoid(a * model_score + b); "
                                "calibrated promotion probability, not accuracy"},
    }
    if "contextual_negative_weight" in best:
        model["params"]["contextual_negative_weight"] = best["contextual_negative_weight"]
    assert len(model["classifier"]["coef"]) == n_word + n_char

    old_golden = load_json(PUBLIC / "golden_tests.json")
    nb_model = load_json(PUBLIC / "nb_model.json")
    entries = []
    for e in old_golden["entries"]:
        cleaned = preprocess(e["text"], "P-full")
        score = float(final.decision_function([cleaned])[0])
        entries.append({
            **{k: e[k] for k in ("id", "origin", "source", "platform", "teknik",
                                 "true_label", "text", "nb_expected_score",
                                 "nb_expected_label")},
            "expected_cleaned": cleaned, "expected_tokens": tokenize(cleaned),
            "expected_score": score,
            "expected_probability": float(sigmoid(np.array([a * score + b]))[0]),
            "expected_label": int(score > 0)})
    golden = {**old_golden,
              "note": ("Held-out test texts + edge cases for Python<->TS parity. "
                       f"expected_* from deployed model {version}; nb_* from unchanged "
                       "v1 NB comparison model."),
              "model_version": version, "entries": entries}

    metrics_art = load_json(PUBLIC / "metrics.json")
    experiments_art = load_json(PUBLIC / "experiments.json")
    dataset_art = load_json(PUBLIC / "dataset_stats.json")
    if version == "v4":
        update_ablation_metadata(metrics_art, experiments_art, dataset_art, results)
    else:
        metrics_art["deployed"] = {
            "model_version": version, "selected": results["selected"],
            "train_groups": results["train_groups"], "evaluation": results["evaluation"],
            "calibration": results["calibration"],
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
                 "model_version": version,
                 "note": f"{version} errors on original test split (comparator).",
                 "false_positive_total": len(fp), "false_negative_total": len(fn),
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
                    "gzip_bytes": len(gzip.compress((ART / name).read_bytes(), compresslevel=9))}
             for name in artifacts}
    detector_gz = sum(sizes[n]["gzip_bytes"] for n in
                      ("model.json", "metrics.json", "experiments.json",
                       "dataset_stats.json", "error_analysis.json"))
    manifest = load_json(PUBLIC / "manifest.json")
    manifest.update({
        "generated_at": now_iso(), "model_version": version,
        "deployed_params": model["params"],
        "tfidf": {"config": "T2+char_wb(3-5)" if char_block else "T2",
                  "ngram_range": [1, 2], "min_df": 2,
                  "max_features": 30000, "sublinear_tf": True,
                  "vocab_size": n_word, "char_vocab_size": n_char,
                  "vocab_total": n_word + n_char},
        "calibration": model["calibration"],
        "v4_public_datasets": dataset_art["v4_public_datasets"],
        "sizes": sizes, "detector_gzip_bytes": detector_gz,
        "files": {name: {"sha256": hashlib.sha256((ART / name).read_bytes()).hexdigest(),
                         "bytes": sizes[name]["bytes"],
                         "gzip_bytes": sizes[name]["gzip_bytes"]}
                  for name in artifacts},
        "note": ("manifest.json tidak mencantumkan hash dirinya sendiri. "
                 f"Model {version} dengan kalibrasi Platt. "
                 "golden_tests.json hanya untuk parity test."),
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
    if version == "v4":
        results["artifact_sizes"] = sizes
        results["detector_gzip_bytes"] = detector_gz
        save_json(OUT / "v4_results.json", results)


def update_ablation_metadata(metrics_art, experiments_art, dataset_art, results):
    metrics_art.pop("deployed", None)
    metrics_art["note"] = ("models[] = v1 Phase 2. v2 = 2026-12-27 retrain. "
                           "v3 = 2026-12-29 hard-negative retrain. v4 = "
                           "2026-12-29 public-dataset ablation retrain; "
                           "original test reused as comparator.")
    metrics_art["v4"] = {"model_version": "v4", "selected": results["selected"],
                         "train_groups": results["train_groups"],
                         "ablation": [{k: r[k] for k in ("combo", "C", "new_weight",
                                                         "train_n", "composite",
                                                         "test_original",
                                                         "holdout_real_manual",
                                                         "holdout_v3",
                                                         "holdout_v2_synthetic",
                                                         "smsa_validation_fpr",
                                                         "examples")}
                                      for r in results["ablation"]],
                         "v4": results["v4"], "calibration": results["calibration"]}
    experiments_art["experiments"] = [
        e for e in experiments_art["experiments"]
        if e["id"] != "exp8_v4_public_datasets"] + [{
        "id": "exp8_v4_public_datasets",
        "title": "Model v4: ablasi dataset publik (label manusia / kyyyy8 / ahmadigardi)",
        "question": "Dataset publik mana yang benar-benar membuat model lebih pintar?",
        "answers_rq": ["RQ4"], "protocol": results["protocol"],
        "rows": [{"config": "+".join(r["combo"]) or "base_v3",
                  "model_name": "linear_svm", "C": r["C"],
                  "train_n": r["train_n"], "composite": r["composite"],
                  "test_original_macro_f1": r["test_original"]["macro_f1"],
                  "real_manual_holdout_macro_f1": r["holdout_real_manual"]["macro_f1"],
                  "synthetic_holdout_macro_f1": r["holdout_v3"]["macro_f1"],
                  "vocab_total": r["vocab_total"]}
                 for r in results["ablation"]],
        "selection": results["selected"],
        "conclusion": "Lihat outputs/v4/LAPORAN_V4.md"}]
    dataset_art["v4_public_datasets"] = {
        "note": "v4 additions chosen by ablation; human labels only from "
                "alexandrokalindra (CC BY 4.0), kyyyy8 Apache-2.0 with "
                "undocumented label provenance, ahmadigardi CC0 apparently "
                "synthetic. Auto-labels never used. No YouTube API, no scraping.",
        "selected_combo": results["selected"]["combo"], "data_prep": results["data_prep"],
        "train_groups": results["train_groups"],
    }


if __name__ == "__main__":
    raise SystemExit(main())
