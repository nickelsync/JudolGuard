import { useState } from "react";
import { useArtifact } from "../lib/artifacts/useArtifact";
import type { ErrorAnalysis, Metrics } from "../lib/artifacts/schema";
import { formatInt, formatScore } from "../lib/utils";
import { Card } from "../components/ui/card";
import { ConfusionMatrix, GroupedBar } from "../components/charts/charts";
import { ArtifactGate } from "../components/system/ArtifactGate";
import { DataTable, EmptyState, StatusChip } from "../components/system";
import { PageHeader, PageShell } from "../components/layout/PageHeader";

const MODEL_LABELS: Record<string, string> = {
  linear_svm: "Linear SVM",
  random_forest: "Random Forest",
  multinomial_nb: "Multinomial NB",
  xgboost: "XGBoost",
  decision_tree: "Decision Tree",
  knn: "KNN",
};

export function modelLabel(name: string): string {
  return MODEL_LABELS[name] ?? name;
}

function Comparison({ metrics }: { metrics: Metrics }) {
  const [selected, setSelected] = useState(metrics.selected_model);
  const current =
    metrics.models.find((m) => m.model_name === selected) ?? metrics.models[0];

  return (
    <div className="flex flex-col gap-6">
      <Card className="p-5 sm:p-6">
        <h2 className="text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
          How the deployed model was chosen
        </h2>
        <p className="mt-3 max-w-3xl text-sm leading-relaxed text-muted">
          All six algorithms were tuned and compared with 5-fold
          cross-validation on the training split only (macro-F1). On this dataset, under this protocol, the highest CV
          score wins; models within half a point are tied and the tie breaks on
          promotion recall, then on artifact size and export simplicity. The
          held-out test set was evaluated exactly once, after selection, and
          never used to pick the model. That rule selected{" "}
          <span className="text-text">
            {modelLabel(metrics.selected_model)}
          </span>
          .
        </p>
      </Card>

      <Card className="overflow-hidden">
        <div className="border-b border-border px-5 py-4">
          <h2 className="text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
            Six algorithms — CV on train, single evaluation on{" "}
            {formatInt(metrics.test_size)} held-out test texts
          </h2>
        </div>
        <DataTable
          caption="Model comparison metrics"
          rows={metrics.models}
          rowKey={(m) => m.model_name}
          highlightKey={metrics.selected_model}
          columns={[
            {
              key: "model",
              header: "Model",
              render: (m) => (
                <span className="flex flex-wrap items-center gap-2 text-text">
                  {modelLabel(m.model_name)}
                  {m.model_name === metrics.selected_model ? (
                    <StatusChip tone="success">Deployed</StatusChip>
                  ) : null}
                </span>
              ),
            },
            {
              key: "cv",
              header: "CV macro-F1",
              align: "right",
              render: (m) =>
                `${formatScore(m.cv.macro_f1_mean)} ±${formatScore(m.cv.macro_f1_std)}`,
            },
            {
              key: "test",
              header: "Test macro-F1",
              align: "right",
              render: (m) => formatScore(m.test.macro_f1),
            },
            {
              key: "ci",
              header: "95% CI",
              align: "right",
              render: (m) =>
                `${formatScore(m.macro_f1_ci95[0])}–${formatScore(m.macro_f1_ci95[1])}`,
            },
            {
              key: "precision",
              header: "Precision",
              align: "right",
              render: (m) => formatScore(m.test.precision),
            },
            {
              key: "recall",
              header: "Recall",
              align: "right",
              render: (m) => formatScore(m.test.recall),
            },
            {
              key: "accuracy",
              header: "Accuracy",
              align: "right",
              render: (m) => formatScore(m.test.accuracy),
            },
            {
              key: "prauc",
              header: "PR-AUC",
              align: "right",
              render: (m) =>
                m.test.pr_auc === null ? "—" : formatScore(m.test.pr_auc),
            },
            {
              key: "hf",
              header: "Test HF only",
              align: "right",
              render: (m) =>
                m.per_source_test?.["hf"]
                  ? formatScore(m.per_source_test["hf"].macro_f1)
                  : "—",
            },
            {
              key: "train",
              header: "Train (s)",
              align: "right",
              render: (m) => m.train_seconds.toFixed(2),
            },
            {
              key: "predict",
              header: "Predict (ms/text)",
              align: "right",
              render: (m) => m.predict_ms_per_text.toFixed(3),
            },
          ]}
        />
        <p className="border-t border-border px-5 py-3 text-xs text-faint">
          Combined test figures are lifted by the template subset (upload
          macro-F1 is 1.0000 for the deployed model); the HF-only column is the
          real-caption signal. Ranking on test matches the CV ranking.
        </p>
      </Card>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card className="p-5 sm:p-6">
          <GroupedBar
            title="CV macro-F1 vs test macro-F1"
            domain={[0.9, 1]}
            data={metrics.models.map((m) => ({
              label: modelLabel(m.model_name).replace("Multinomial ", ""),
              cv: m.cv.macro_f1_mean,
              test: m.test.macro_f1,
            }))}
            series={[
              { key: "cv", label: "CV (train)", color: "var(--chart-3)" },
              {
                key: "test",
                label: "Test (held-out)",
                color: "var(--chart-1)",
              },
            ]}
          />
          <p className="mt-2 text-xs text-faint">
            Axis starts at 0.90 so the small gaps stay visible; exact values are
            in the table above.
          </p>
        </Card>
        <Card className="p-5 sm:p-6">
          <div className="mb-4 flex flex-wrap items-center gap-3">
            <label
              htmlFor="cm-model"
              className="text-[11px] font-medium uppercase tracking-[0.08em] text-faint"
            >
              Confusion matrix for
            </label>
            <select
              id="cm-model"
              value={selected}
              onChange={(e) => setSelected(e.target.value)}
              className="min-h-[44px] rounded border border-border-strong bg-surface-2 px-3 text-sm text-text"
            >
              {metrics.models.map((m) => (
                <option key={m.model_name} value={m.model_name}>
                  {modelLabel(m.model_name)}
                  {m.model_name === metrics.selected_model ? " (deployed)" : ""}
                </option>
              ))}
            </select>
          </div>
          <ConfusionMatrix
            title={`${modelLabel(current.model_name)} on the held-out test set`}
            tn={current.confusion_matrix.tn}
            fp={current.confusion_matrix.fp}
            fn={current.confusion_matrix.fn}
            tp={current.confusion_matrix.tp}
          />
          <dl className="tabular mt-4 grid grid-cols-2 gap-x-6 gap-y-2 text-sm">
            <dt className="text-muted">Preprocessing</dt>
            <dd className="font-mono text-[13px] text-text">
              {current.preprocessing_profile}
            </dd>
            <dt className="text-muted">TF-IDF</dt>
            <dd className="font-mono text-[13px] text-text">
              {current.tfidf?.config ?? "T2"} (unigram + bigram)
            </dd>
            <dt className="text-muted">Tuned params</dt>
            <dd className="break-all font-mono text-[13px] text-text">
              {JSON.stringify(current.params)}
            </dd>
            <dt className="text-muted">PR-AUC</dt>
            <dd className="text-text">
              {current.test.pr_auc === null
                ? "not available"
                : formatScore(current.test.pr_auc)}
            </dd>
          </dl>
        </Card>
      </div>
    </div>
  );
}

function Errors({ analysis }: { analysis: ErrorAnalysis }) {
  const fps = analysis.top_errors.filter((e) => e.kind === "false_positive");
  const fns = analysis.top_errors.filter((e) => e.kind === "false_negative");
  const renderList = (title: string, rows: typeof fps) => (
    <div>
      <h3 className="text-sm font-medium text-text">{title}</h3>
      {rows.length === 0 ? (
        <EmptyState title="No errors of this kind" />
      ) : (
        <ul className="mt-3 flex flex-col gap-3">
          {rows.map((e, i) => (
            <li
              key={`${e.kind}-${i}`}
              className="rounded border border-border bg-surface-2 p-3"
            >
              <p className="flex flex-wrap gap-2 text-xs text-faint">
                <StatusChip
                  tone={e.kind === "false_positive" ? "danger" : "warning"}
                >
                  {e.kind.replace("_", " ")}
                </StatusChip>
                <span>
                  {e.source}
                  {e.platform ? ` · ${e.platform}` : ""}
                  {e.teknik ? ` · ${e.teknik}` : ""}
                </span>
                <span className="tabular font-mono">
                  score {e.score >= 0 ? "+" : ""}
                  {e.score.toFixed(3)}
                </span>
              </p>
              <p className="mt-2 whitespace-pre-wrap break-words text-sm text-muted">
                {e.text_masked_truncated}
              </p>
            </li>
          ))}
        </ul>
      )}
    </div>
  );

  return (
    <Card className="p-5 sm:p-6">
      <h2 className="text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
        Error analysis — {modelLabel(analysis.model_name)} on the test set
      </h2>
      <p className="tabular mt-3 text-sm text-muted">
        {analysis.false_positive_total ?? fps.length} false positives,{" "}
        {analysis.false_negative_total ?? fns.length} false negatives, all in
        the HF caption subset
        {analysis.fn_by_platform_hf
          ? ` (false negatives by platform: ${Object.entries(
              analysis.fn_by_platform_hf,
            )
              .map(([p, n]) => `${p} ${n}`)
              .join(", ")})`
          : ""}
        . Short or brand-only captions dominate the misses; an anti-gambling
        text is among the false alarms. {analysis.note}
      </p>
      <div className="mt-5 grid gap-6 lg:grid-cols-2">
        {renderList("False positives (flagged, actually non-promotion)", fps)}
        {renderList("False negatives (missed promotions)", fns)}
      </div>
    </Card>
  );
}

export function Models() {
  const metrics = useArtifact("metrics");
  const errors = useArtifact("error_analysis");
  return (
    <PageShell>
      <PageHeader
        eyebrow="Model comparison"
        title="Six algorithms, one deployed"
        description="Cross-validation and held-out test metrics for all six trained models, confusion matrices, and the selection rule that picked Linear SVM — chosen on training CV, never on the test set."
      />
      <ArtifactGate state={metrics} artifactLabel="metrics.json">
        {(data: Metrics) => <Comparison metrics={data} />}
      </ArtifactGate>
      <div className="mt-6">
        <ArtifactGate state={errors} artifactLabel="error_analysis.json">
          {(data: ErrorAnalysis) => <Errors analysis={data} />}
        </ArtifactGate>
      </div>
    </PageShell>
  );
}
