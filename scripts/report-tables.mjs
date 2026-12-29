#!/usr/bin/env node
/**
 * QA-08 report tables generator.
 *
 * Prints Markdown tables for the final report directly from
 * public/artifacts/*.json so the report and the app can never disagree.
 * Usage:
 *   node scripts/report-tables.mjs                 # print to stdout
 *   node scripts/report-tables.mjs --out outputs/phase7/REPORT_TABLES.md
 */
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const load = (name) =>
  JSON.parse(readFileSync(resolve(root, "public/artifacts", name), "utf8"));

const metrics = load("metrics.json");
const experiments = load("experiments.json").experiments;
const dataset = load("dataset_stats.json");
const manifest = load("manifest.json");

const f4 = (v) => (v == null ? "—" : Number(v).toFixed(4));
const pm = (mean, std) => `${f4(mean)} ± ${f4(std)}`;
const int = (v) => Number(v).toLocaleString("en-US");
const esc = (s) => String(s).replaceAll("|", "\\|");
const table = (head, rows) =>
  [
    `| ${head.join(" | ")} |`,
    `| ${head.map(() => "---").join(" | ")} |`,
    ...rows.map((r) => `| ${r.join(" | ")} |`),
  ].join("\n");
const byId = (id) => experiments.find((e) => e.id === id);

const out = [];
out.push(
  "# JudolGuard — Tabel Laporan (dibangkitkan dari artefak)",
  "",
  "> Dihasilkan oleh `node scripts/report-tables.mjs` langsung dari",
  "> `public/artifacts/*.json`. Jangan sunting angka di berkas ini;",
  "> ubah artefaknya lewat pipeline, lalu jalankan ulang skripnya.",
  "",
);

// --- Dataset summary -------------------------------------------------------
out.push(
  "## Tabel 1. Ringkasan dataset gabungan",
  "",
  table(
    ["Besaran", "Nilai"],
    [
      ["Baris mentah (HF + upload)", int(dataset.n_raw)],
      ["Baris bersih", int(dataset.n_clean)],
      ["Label 0 (non-promosi)", int(dataset.label_counts["0"])],
      ["Label 1 (promosi)", int(dataset.label_counts["1"])],
      [
        "HF bersih (0 / 1)",
        `${int(dataset.source_x_label.hf["0"])} / ${int(dataset.source_x_label.hf["1"])}`,
      ],
      [
        "Upload bersih (0 / 1)",
        `${int(dataset.source_x_label.upload["0"])} / ${int(dataset.source_x_label.upload["1"])}`,
      ],
      ["Train / test", `${int(metrics.train_size)} / ${int(metrics.test_size)}`],
      ["Kombinasi terpilih", metrics.combo],
      ["Model terdeploy", metrics.selected_model],
    ],
  ),
  "",
);

// --- Exp 1 -----------------------------------------------------------------
const exp1 = byId("exp1_baseline");
out.push(
  "## Tabel 2. Exp 1 — Baseline enam algoritma (parameter default, P-min + TF-IDF T2, CV di train)",
  "",
  table(
    ["Model", "CV macro-F1", "CV recall (kelas 1)", "HF macro-F1", "Upload macro-F1"],
    [...exp1.rows]
      .sort((a, b) => b.cv_macro_f1_mean - a.cv_macro_f1_mean)
      .map((r) => [
        r.model_name,
        pm(r.cv_macro_f1_mean, r.cv_macro_f1_std),
        f4(r.cv_recall_mean),
        f4(r.per_source_cv.hf.macro_f1),
        f4(r.per_source_cv.upload.macro_f1),
      ]),
  ),
  "",
);

// --- Exp 2 + Exp 3 factorial summary --------------------------------------
const exp2 = byId("exp2_tfidf");
out.push(
  "## Tabel 3. Exp 2 + Exp 3 — Faktorial TF-IDF × preprocessing (CV di train, parameter default)",
  "",
  table(
    ["Konfigurasi", "Rata-rata macro-F1 (6 model)", "Model terbaik", "Macro-F1 terbaik", "Rata-rata HF", "Rata-rata upload"],
    Object.entries(exp2.summary).map(([cfg, s]) => [
      cfg,
      f4(s.mean_macro_f1_across_models),
      s.best_model,
      pm(s.best_macro_f1, s.best_macro_f1_std),
      f4(s.mean_hf_macro_f1),
      f4(s.mean_upload_macro_f1),
    ]),
  ),
  "",
  `Kesimpulan artefak: ${exp2.conclusion}`,
  "",
);

// --- Exp 5 tuning ----------------------------------------------------------
const exp5 = byId("exp5_tuning");
out.push(
  "## Tabel 4. Exp 5 — Hyperparameter tuning (T2 + P-full, CV di train)",
  "",
  table(
    ["Model", "Pencarian", "Kandidat", "Parameter terbaik", "CV macro-F1", "CV recall (kelas 1)"],
    [...exp5.rows]
      .sort((a, b) => b.cv_macro_f1_mean - a.cv_macro_f1_mean)
      .map((r) => [
        r.model_name,
        r.search,
        String(r.n_candidates),
        esc(JSON.stringify(r.best_params)),
        pm(r.cv_macro_f1_mean, r.cv_macro_f1_std),
        f4(r.cv_recall_mean),
      ]),
  ),
  "",
  "Aturan pemilihan (plan §7):",
  ...exp5.selection.steps.map((s) => `- ${s}`),
  "",
);

// --- Final test metrics ----------------------------------------------------
out.push(
  `## Tabel 5. Evaluasi test satu kali (n = ${int(metrics.test_size)}; model tuned dilatih ulang di full train)`,
  "",
  table(
    ["Model", "Accuracy", "Precision", "Recall", "F1", "Macro-F1", "CI95 macro-F1", "PR-AUC", "TN/FP/FN/TP", "Train (s)", "Prediksi (ms/teks)"],
    metrics.models.map((m) => [
      m.model_name === metrics.selected_model
        ? `**${m.model_name} (terdeploy)**`
        : m.model_name,
      f4(m.test.accuracy),
      f4(m.test.precision),
      f4(m.test.recall),
      f4(m.test.f1),
      f4(m.test.macro_f1),
      `[${f4(m.macro_f1_ci95[0])}, ${f4(m.macro_f1_ci95[1])}]`,
      f4(m.test.pr_auc),
      `${m.confusion_matrix.tn}/${m.confusion_matrix.fp}/${m.confusion_matrix.fn}/${m.confusion_matrix.tp}`,
      String(m.train_seconds),
      String(m.predict_ms_per_text),
    ]),
  ),
  "",
  `Ranking CV: ${metrics.cv_ranking.join(" > ")}.`,
  `Ranking test: ${metrics.test_ranking.join(" > ")}.`,
  "",
  "### Tabel 6. Macro-F1 test per sumber",
  "",
  table(
    ["Model", "HF (caption asli)", "Upload (template pengaburan)"],
    metrics.models.map((m) => [
      m.model_name,
      f4(m.per_source_test.hf.macro_f1),
      f4(m.per_source_test.upload.macro_f1),
    ]),
  ),
  "",
);

// --- Exp 4 holdouts --------------------------------------------------------
const exp4 = byId("exp4_holdouts");
out.push(
  "## Tabel 7. Exp 4 — Holdout generalisasi (model terpilih; evaluasi robustness, bukan untuk pemilihan model)",
  "",
  table(
    ["Skenario", "n train", "n test", "Accuracy", "Precision", "Recall", "F1", "Macro-F1"],
    exp4.rows.map((r) => [
      r.config,
      int(r.n_train),
      int(r.n_test),
      f4(r.accuracy),
      f4(r.precision),
      f4(r.recall),
      f4(r.f1),
      f4(r.macro_f1),
    ]),
  ),
  "",
  `Catatan protokol: ${exp4.protocol.note}`,
  "",
);

// --- Artifact sizes --------------------------------------------------------
out.push(
  "## Tabel 8. Ukuran artefak (dari manifest)",
  "",
  table(
    ["Berkas", "Byte", "Gzip byte"],
    Object.entries(manifest.sizes).map(([name, s]) => [
      name,
      int(s.bytes),
      int(s.gzip_bytes),
    ]),
  ),
  "",
  `Total gzip rute Detector menurut manifest: ${int(manifest.detector_gzip_bytes)} byte.`,
  `Vocab TF-IDF: ${int(manifest.tfidf.vocab_size)} term; preprocessing ${manifest.preprocessing_profile}; seed ${manifest.environment.seed}.`,
  "",
);

const text = out.join("\n");
const outIdx = process.argv.indexOf("--out");
if (outIdx >= 0 && process.argv[outIdx + 1]) {
  const dest = resolve(root, process.argv[outIdx + 1]);
  mkdirSync(dirname(dest), { recursive: true });
  writeFileSync(dest, text);
  console.log(`wrote ${dest} (${text.length} chars)`);
} else {
  process.stdout.write(text);
}
