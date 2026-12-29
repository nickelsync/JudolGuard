import { useArtifact } from "../lib/artifacts/useArtifact";
import type { DatasetStats } from "../lib/artifacts/schema";
import { formatInt } from "../lib/utils";
import { Card } from "../components/ui/card";
import { BarChart, GroupedBar, Histogram } from "../components/charts/charts";
import { ArtifactGate } from "../components/system/ArtifactGate";
import { DataTable, StatCard, StatusChip } from "../components/system";
import { PageHeader, PageShell } from "../components/layout/PageHeader";

const PROMO = "var(--danger)";
const NORMAL = "var(--success)";

function classRows(record: Record<string, Record<string, number>>) {
  return Object.entries(record).map(([label, counts]) => ({
    label,
    nonPromotion: counts["0"] ?? 0,
    promotion: counts["1"] ?? 0,
  }));
}

const CLASS_SERIES = [
  { key: "nonPromotion", label: "Non-promotion", color: NORMAL },
  { key: "promotion", label: "Promotion", color: PROMO },
];

function Explorer({ stats }: { stats: DatasetStats }) {
  const quality = stats.quality_audit;
  const removed = quality
    ? Object.values(quality.clean_log.removed_by_reason).reduce(
        (a, b) => a + b,
        0,
      )
    : stats.n_raw - stats.n_clean;
  const topPromo = (stats.top_terms_by_label?.by_label["1"] ?? []).slice(0, 10);
  const topNormal = (stats.top_terms_by_label?.by_label["0"] ?? []).slice(
    0,
    10,
  );
  const hist = stats.text_len_chars_histogram;

  return (
    <div className="flex flex-col gap-6">
      <section
        aria-label="Dataset size"
        className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4"
      >
        <StatCard
          label="Clean rows"
          value={formatInt(stats.n_clean)}
          caption={`From ${formatInt(stats.n_raw)} raw rows across two sources.`}
          chip="Audited"
          chipTone="success"
        />
        <StatCard
          label="Non-promotion"
          value={formatInt(stats.label_counts["0"] ?? 0)}
          caption="Label 0 after cleaning."
        />
        <StatCard
          label="Promotion"
          value={formatInt(stats.label_counts["1"] ?? 0)}
          caption="Label 1 after cleaning."
        />
        <StatCard
          label="Rows removed"
          value={formatInt(removed)}
          caption="Normalized duplicates and one conflicting-label minority row, all logged."
          chip="Dedup"
          chipTone="warning"
        />
      </section>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card className="p-5 sm:p-6">
          <GroupedBar
            title="Class × source (clean)"
            data={classRows(stats.source_x_label).map((r) => ({
              ...r,
              label: r.label === "hf" ? "HF captions" : "Upload templates",
            }))}
            series={CLASS_SERIES}
          />
          <p className="mt-2 text-xs text-faint">
            Real captions (HF) plus template-generated obfuscated texts
            (upload). Combined figures do not prove real-world generalization.
          </p>
        </Card>
        <Card className="p-5 sm:p-6">
          <GroupedBar
            title="Class × platform (HF subset only)"
            data={classRows(stats.platform_x_label_hf_only)}
            series={CLASS_SERIES}
          />
          <p className="mt-2 text-xs text-faint">
            TikTok captions are mostly non-promotion, which is why the platform
            holdout there is the hardest (see Experiments, Exp 4).
          </p>
        </Card>
        <Card className="p-5 sm:p-6">
          <GroupedBar
            title="Class × obfuscation technique (upload subset only)"
            data={classRows(stats.teknik_x_label_upload_only)}
            series={CLASS_SERIES}
          />
          <p className="mt-2 text-xs text-faint">
            Technique does not leak the label: the promotion share stays near
            the global rate in every row.
            {stats.templates_upload_only
              ? ` ${stats.templates_upload_only.count} templates, ${stats.templates_upload_only.rows_per_template_min}–${stats.templates_upload_only.rows_per_template_max} rows each.`
              : ""}
          </p>
        </Card>
        {hist?.by_label ? (
          <Card className="p-5 sm:p-6">
            <Histogram
              title="Text length in characters, by class"
              bins={hist.bins}
              series={[
                {
                  label: "Non-promotion",
                  color: NORMAL,
                  counts: hist.bins.map((b) => hist.by_label?.["0"]?.[b] ?? 0),
                },
                {
                  label: "Promotion",
                  color: PROMO,
                  counts: hist.bins.map((b) => hist.by_label?.["1"]?.[b] ?? 0),
                },
              ]}
            />
            <p className="mt-2 text-xs text-faint">
              Upload texts are short templates; HF captions run much longer.
              {stats.mean_tokens_per_text_by_source
                ? ` Mean tokens per text: HF ${stats.mean_tokens_per_text_by_source["hf"]}, upload ${stats.mean_tokens_per_text_by_source["upload"]}.`
                : ""}
            </p>
          </Card>
        ) : null}
      </div>

      {quality ? (
        <Card className="p-5 sm:p-6">
          <h2 className="text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
            Data-quality summary
          </h2>
          <div className="mt-4 grid gap-6 md:grid-cols-3">
            {(
              [
                [
                  "Cleaning log",
                  [
                    ["Raw rows", quality.clean_log.raw_rows],
                    ["Clean rows", quality.clean_log.clean_rows],
                    ...Object.entries(quality.clean_log.removed_by_reason).map(
                      ([reason, n]) =>
                        [`Removed: ${reason.replace(/_/g, " ")}`, n] as const,
                    ),
                  ],
                ],
                [
                  "HF captions",
                  [
                    ["Rows", quality.hf.rows],
                    ["Empty text", quality.hf.empty_text],
                    ["Exact-unique text", quality.hf.exact_unique_text],
                    [
                      "Normalized-unique text",
                      quality.hf.normalized_unique_text,
                    ],
                    [
                      "Duplicate extra rows",
                      quality.hf.normalized_duplicate_extra_rows,
                    ],
                    [
                      "Conflicting-label groups",
                      quality.hf.normalized_conflicting_label_groups,
                    ],
                  ],
                ],
                [
                  "Upload templates",
                  [
                    ["Rows", quality.upload.rows],
                    ["Empty text", quality.upload.empty_text],
                    ["Exact-unique text", quality.upload.exact_unique_text],
                    [
                      "Normalized-unique text",
                      quality.upload.normalized_unique_text,
                    ],
                    [
                      "Duplicate extra rows",
                      quality.upload.normalized_duplicate_extra_rows,
                    ],
                    [
                      "Conflicting-label groups",
                      quality.upload.normalized_conflicting_label_groups,
                    ],
                  ],
                ],
              ] as const
            ).map(([title, rows]) => (
              <div key={title}>
                <h3 className="text-sm font-medium text-text">{title}</h3>
                <dl className="tabular mt-2 flex flex-col gap-1.5 text-sm">
                  {rows.map(([k, v]) => (
                    <div key={k} className="flex justify-between gap-4">
                      <dt className="text-muted">{k}</dt>
                      <dd className="text-text">{formatInt(v)}</dd>
                    </div>
                  ))}
                </dl>
              </div>
            ))}
          </div>
          <p className="mt-4 text-xs text-faint">
            Only the text column is a model feature. Source, platform,
            technique, and template id are analysis metadata for stratification
            and holdouts, never features.
          </p>
        </Card>
      ) : null}

      <div className="grid gap-6 lg:grid-cols-2">
        <Card className="p-5 sm:p-6">
          <BarChart
            title="Top terms — promotion texts (after P-full)"
            valueLabel="Occurrences"
            data={topPromo.map((t) => ({
              label: t.term,
              value: t.count,
              color: PROMO,
            }))}
          />
        </Card>
        <Card className="p-5 sm:p-6">
          <BarChart
            title="Top terms — non-promotion texts (after P-full)"
            valueLabel="Occurrences"
            data={topNormal.map((t) => ({
              label: t.term,
              value: t.count,
              color: NORMAL,
            }))}
          />
        </Card>
      </div>
      <p className="-mt-2 text-xs text-faint">
        {stats.top_terms_by_label?.note} Frequency in the training data, not
        evidence by itself — the model weighs every term jointly.
      </p>

      {stats.sample_rows && stats.sample_rows.length > 0 ? (
        <Card className="overflow-hidden">
          <div className="border-b border-border px-5 py-4">
            <h2 className="text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
              Masked sample rows ({stats.sample_rows.length})
            </h2>
            <p className="mt-1 text-xs text-faint">{stats.sample_rows_note}</p>
          </div>
          <div className="max-h-[480px] overflow-auto">
            <DataTable
              caption="Masked dataset sample rows"
              rows={stats.sample_rows}
              rowKey={(r) =>
                `${r.source}-${r.label}-${r.text_masked_truncated.slice(0, 40)}`
              }
              columns={[
                { key: "source", header: "Source", render: (r) => r.source },
                {
                  key: "slice",
                  header: "Platform / technique",
                  render: (r) => r.platform ?? r.teknik ?? "—",
                },
                {
                  key: "label",
                  header: "Label",
                  render: (r) => (
                    <StatusChip tone={r.label === 1 ? "danger" : "success"}>
                      {r.label === 1 ? "Promotion" : "Non-promotion"}
                    </StatusChip>
                  ),
                },
                {
                  key: "text",
                  header: "Text (masked, truncated)",
                  render: (r) => (
                    <span className="block max-w-[520px] whitespace-pre-wrap break-words text-text">
                      {r.text_masked_truncated}
                    </span>
                  ),
                },
              ]}
            />
          </div>
        </Card>
      ) : null}

      <Card className="p-5 sm:p-6">
        <h2 className="text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
          Citation and attribution
        </h2>
        <ul className="mt-3 flex flex-col gap-2 text-sm text-muted">
          <li>
            Ekaputra (2026),{" "}
            <span className="font-mono text-[13px] text-text">
              0xRafie/indonesian-gambling-multimodal-dataset
            </span>{" "}
            on Hugging Face — real Facebook/TikTok/X captions, academic use.
            License note, stated as found: dataset-card metadata says
            cc-by-nc-4.0 while the README text says CC BY 4.0; both are cited
            here.
          </li>
          <li>
            Uploaded JudolGuardData template dataset — synthetic
            template-generated texts with seven obfuscation techniques, combined
            with the captions above.
          </li>
          {stats.dataset ? <li>{stats.dataset.disclaimer}</li> : null}
        </ul>
      </Card>
    </div>
  );
}

export function Dataset() {
  const stats = useArtifact("dataset_stats");
  return (
    <PageShell>
      <PageHeader
        eyebrow="Dataset explorer"
        title="Two sources, audited before training"
        description="Class balance by source, platform, and obfuscation technique; text-length distributions; the cleaning log; and the citation card for both datasets. Every number on this page traces to dataset_stats.json."
      />
      <ArtifactGate state={stats} artifactLabel="dataset_stats.json">
        {(data: DatasetStats) => <Explorer stats={data} />}
      </ArtifactGate>
    </PageShell>
  );
}
