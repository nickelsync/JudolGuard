import { useEffect, useRef, useState } from "react";
import { Download, X } from "lucide-react";
import { useArtifact } from "../lib/artifacts/useArtifact";
import type { Experiments as ExperimentsData } from "../lib/artifacts/schema";
import { downloadCsv, toCsv } from "../lib/csv";
import { formatScore } from "../lib/utils";
import { Button } from "../components/ui/button";
import { Card } from "../components/ui/card";
import { BarChart } from "../components/charts/charts";
import { ArtifactGate } from "../components/system/ArtifactGate";
import { DataTable, StatusChip } from "../components/system";
import { PageHeader, PageShell } from "../components/layout/PageHeader";
import { modelLabel } from "./Models";

type Row = Record<string, unknown>;
type Experiment = ExperimentsData["experiments"][number];

function num(row: Row, key: string): number | null {
  const v = row[key];
  return typeof v === "number" ? v : null;
}
function str(row: Row, key: string): string {
  const v = row[key];
  return typeof v === "string" ? v : "";
}

/** One-line honest takeaway per experiment, numbers from the artifact. */
function takeaway(exp: Experiment): string {
  const rows = exp.rows as Row[];
  if (exp.id === "exp4_holdouts") {
    const byConfig = new Map(rows.map((r) => [str(r, "config"), r]));
    const tiktok = byConfig.get("4a_platform_holdout_TikTok");
    const template = rows.find((r) => str(r, "config").includes("template"));
    const transfers = rows.filter((r) => str(r, "config").includes("transfer"));
    const parts: string[] = [];
    if (tiktok)
      parts.push(
        `TikTok platform holdout drops to ${formatScore(num(tiktok, "macro_f1") ?? 0)}`,
      );
    if (template)
      parts.push(
        `unseen templates ${formatScore(num(template, "macro_f1") ?? 0)}`,
      );
    if (transfers.length)
      parts.push(
        `cross-source transfer ${transfers
          .map((r) => formatScore(num(r, "macro_f1") ?? 0))
          .join("–")}`,
      );
    const teknik = rows
      .filter((r) => str(r, "config").includes("teknik_holdout"))
      .map((r) => num(r, "macro_f1"))
      .filter((v): v is number => v !== null);
    const teknikText = teknik.length
      ? ` Held-out obfuscation techniques (same templates) score ${formatScore(Math.min(...teknik))}–${formatScore(Math.max(...teknik))} macro-F1 in this holdout.`
      : "";
    return `Generalization is the weak point, shown as measured: ${parts.join(", ")}.${teknikText}`;
  }
  const best = [...rows].sort(
    (a, b) =>
      (num(b, "cv_macro_f1_mean") ?? 0) - (num(a, "cv_macro_f1_mean") ?? 0),
  )[0];
  if (!best) return "";
  const who = best["model_name"]
    ? modelLabel(str(best, "model_name"))
    : str(best, "config");
  return `Highest CV macro-F1 in this experiment: ${who} at ${formatScore(num(best, "cv_macro_f1_mean") ?? 0)}${best["config"] ? ` (${str(best, "config")})` : ""}.`;
}

function exportExperiment(exp: Experiment) {
  const rows = exp.rows as Row[];
  const keys = [...new Set(rows.flatMap((r) => Object.keys(r)))].filter((k) =>
    rows.every((r) => typeof r[k] !== "object" || r[k] === null),
  );
  const csv = toCsv(
    keys,
    rows.map((r) =>
      keys.map((k) => {
        const v = r[k];
        return typeof v === "number" || typeof v === "string"
          ? v
          : v === null || v === undefined
            ? ""
            : JSON.stringify(v);
      }),
    ),
  );
  downloadCsv(`judolguard-${exp.id}.csv`, csv);
}

function ExperimentTable({ exp }: { exp: Experiment }) {
  const rows = exp.rows as Row[];
  if (exp.id === "exp4_holdouts") {
    return (
      <DataTable
        caption={`${exp.title} results`}
        rows={rows}
        rowKey={(r) => str(r, "config")}
        columns={[
          {
            key: "config",
            header: "Scenario",
            render: (r) => (
              <span className="font-mono text-xs text-text">
                {str(r, "config")}
              </span>
            ),
          },
          {
            key: "n",
            header: "Train / test",
            align: "right",
            render: (r) =>
              `${(num(r, "n_train") ?? 0).toLocaleString("en-US")} / ${(num(r, "n_test") ?? 0).toLocaleString("en-US")}`,
          },
          {
            key: "macro",
            header: "Macro-F1",
            align: "right",
            render: (r) => formatScore(num(r, "macro_f1") ?? 0),
          },
          {
            key: "precision",
            header: "Precision",
            align: "right",
            render: (r) => formatScore(num(r, "precision") ?? 0),
          },
          {
            key: "recall",
            header: "Recall",
            align: "right",
            render: (r) => formatScore(num(r, "recall") ?? 0),
          },
        ]}
      />
    );
  }
  return (
    <DataTable
      caption={`${exp.title} results`}
      rows={rows}
      rowKey={(r) => `${str(r, "config")}-${str(r, "model_name")}`}
      columns={[
        {
          key: "config",
          header: "Config",
          render: (r) => (
            <span className="font-mono text-xs text-text">
              {str(r, "config")}
            </span>
          ),
        },
        {
          key: "model",
          header: "Model",
          render: (r) => modelLabel(str(r, "model_name")),
        },
        {
          key: "cv",
          header: "CV macro-F1",
          align: "right",
          render: (r) =>
            `${formatScore(num(r, "cv_macro_f1_mean") ?? 0)} ±${formatScore(num(r, "cv_macro_f1_std") ?? 0)}`,
        },
        {
          key: "recall",
          header: "CV recall",
          align: "right",
          render: (r) => formatScore(num(r, "cv_recall_mean") ?? 0),
        },
        ...(exp.id === "exp5_tuning"
          ? [
              {
                key: "params",
                header: "Best params",
                render: (r: Row) => (
                  <span className="break-all font-mono text-xs">
                    {JSON.stringify(r["best_params"])}
                  </span>
                ),
              },
            ]
          : []),
      ]}
    />
  );
}

function DetailDrawer({
  exp,
  onClose,
}: {
  exp: Experiment;
  onClose: () => void;
}) {
  const closeRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div className="fixed inset-0 z-50 flex justify-end" role="presentation">
      <button
        type="button"
        aria-label="Close experiment details"
        onClick={onClose}
        className="absolute inset-0 cursor-default bg-bg/70"
      />
      <div
        role="dialog"
        aria-modal="true"
        aria-label={exp.title}
        className="relative flex h-full w-full max-w-2xl flex-col overflow-y-auto border-l border-border-strong bg-surface p-5 sm:p-6"
      >
        <div className="flex items-start justify-between gap-4">
          <div>
            <p className="text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
              {exp.id.replace(/_/g, " ")}
              {exp.answers_rq?.length
                ? ` · answers ${exp.answers_rq.join(", ")}`
                : ""}
            </p>
            <h2 className="mt-2 text-2xl font-medium tracking-[-0.02em] text-text">
              {exp.title}
            </h2>
          </div>
          <button
            ref={closeRef}
            type="button"
            onClick={onClose}
            aria-label="Close"
            className="flex min-h-[44px] min-w-[44px] items-center justify-center rounded border border-border-strong text-muted hover:bg-surface-2 hover:text-text"
          >
            <X size={18} strokeWidth={1.5} aria-hidden />
          </button>
        </div>

        <h3 className="mt-6 text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
          Research question
        </h3>
        <p className="mt-2 text-sm text-muted">{exp.question}</p>

        <h3 className="mt-6 text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
          Protocol
        </h3>
        <dl className="mt-2 flex flex-col gap-1.5 text-sm">
          {Object.entries(exp.protocol).map(([k, v]) => (
            <div key={k} className="flex gap-4">
              <dt className="w-32 shrink-0 text-muted">{k}</dt>
              <dd className="break-words font-mono text-[13px] text-text">
                {typeof v === "object" ? JSON.stringify(v) : String(v)}
              </dd>
            </div>
          ))}
        </dl>

        <p className="mt-6 text-sm leading-relaxed text-muted">
          {takeaway(exp)}
        </p>

        <div className="mt-6 overflow-hidden rounded border border-border">
          <ExperimentTable exp={exp} />
        </div>

        <div className="mt-6">
          <Button
            variant="outline"
            onClick={() => exportExperiment(exp)}
            className="min-h-[44px]"
          >
            <Download size={16} strokeWidth={1.5} aria-hidden />
            Export this table as CSV
          </Button>
        </div>
      </div>
    </div>
  );
}

function Lab({ data }: { data: ExperimentsData }) {
  const [openId, setOpenId] = useState<string | null>(null);
  const [featured, ...rest] = data.experiments;
  const open = data.experiments.find((e) => e.id === openId) ?? null;
  const exp4 = data.experiments.find((e) => e.id === "exp4_holdouts");

  return (
    <div className="flex flex-col gap-6">
      {featured ? (
        <Card className="p-5 sm:p-6">
          <div className="flex flex-wrap items-center gap-2">
            <StatusChip tone="neutral">Featured · Exp 1</StatusChip>
            {featured.answers_rq?.map((rq) => (
              <StatusChip key={rq} tone="neutral">
                {rq}
              </StatusChip>
            ))}
          </div>
          <h2 className="mt-3 text-2xl font-medium tracking-[-0.02em] text-text">
            {featured.title}
          </h2>
          <p className="mt-2 max-w-3xl text-sm text-muted">
            {featured.question} {takeaway(featured)}
          </p>
          <div className="mt-5">
            <BarChart
              title="Baseline CV macro-F1 by algorithm (P-min + TF-IDF T2)"
              valueLabel="CV macro-F1"
              domain={[0.9, 1]}
              data={(featured.rows as Row[]).map((r, i) => ({
                label: modelLabel(str(r, "model_name")).replace(
                  "Multinomial ",
                  "",
                ),
                value: num(r, "cv_macro_f1_mean") ?? 0,
                color: i === 0 ? "var(--chart-1)" : undefined,
              }))}
            />
          </div>
          <Button
            variant="outline"
            onClick={() => setOpenId(featured.id)}
            className="mt-4 min-h-[44px]"
          >
            Protocol and full table
          </Button>
        </Card>
      ) : null}

      <div className="grid gap-4 md:grid-cols-2">
        {rest.map((exp, i) => (
          <Card key={exp.id} className="flex flex-col p-5 sm:p-6">
            <div className="flex flex-wrap items-center gap-2">
              <StatusChip tone="neutral">Exp {i + 2}</StatusChip>
              {exp.answers_rq?.map((rq) => (
                <StatusChip key={rq} tone="neutral">
                  {rq}
                </StatusChip>
              ))}
              <span className="tabular text-xs text-faint">
                {(exp.rows as Row[]).length} result rows
              </span>
            </div>
            <h2 className="mt-3 text-lg font-medium text-text">{exp.title}</h2>
            <p className="mt-2 text-sm text-muted">{exp.question}</p>
            <p className="mt-2 text-sm leading-relaxed text-muted">
              {takeaway(exp)}
            </p>
            <div className="mt-auto flex flex-wrap gap-3 pt-5">
              <Button
                variant="outline"
                onClick={() => setOpenId(exp.id)}
                className="min-h-[44px]"
              >
                Details
              </Button>
              <Button
                variant="ghost"
                onClick={() => exportExperiment(exp)}
                className="min-h-[44px]"
              >
                <Download size={16} strokeWidth={1.5} aria-hidden />
                CSV
              </Button>
            </div>
          </Card>
        ))}
      </div>

      {exp4 ? (
        <Card className="overflow-hidden">
          <div className="border-b border-border px-5 py-4">
            <h2 className="text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
              Exp 4 holdouts in full — including the low numbers
            </h2>
            <p className="mt-1 text-xs text-faint">
              Robustness evaluation only, never used for model selection. TF-IDF
              is fit on the training side of each scenario.
            </p>
          </div>
          <ExperimentTable exp={exp4} />
        </Card>
      ) : null}

      {open ? (
        <DetailDrawer exp={open} onClose={() => setOpenId(null)} />
      ) : null}
    </div>
  );
}

export function Experiments() {
  const experiments = useArtifact("experiments");
  return (
    <PageShell>
      <PageHeader
        eyebrow="Experiment lab"
        title="Our latest results"
        description="Five experiments with protocols: baseline comparison, TF-IDF configuration, preprocessing profiles, generalization holdouts, and hyperparameter tuning — including the numbers that went down, not only the ones that went up."
      />
      <ArtifactGate state={experiments} artifactLabel="experiments.json">
        {(data: ExperimentsData) => <Lab data={data} />}
      </ArtifactGate>
    </PageShell>
  );
}
