import { Database, ShieldAlert, ShieldCheck } from "lucide-react";
import { useArtifact } from "../lib/artifacts/useArtifact";
import { formatInt, formatScore } from "../lib/utils";
import {
  BarChart,
  ConfusionMatrix,
  GroupedBar,
  Histogram,
} from "../components/charts/charts";
import {
  Button,
  Card,
  CrosshairPanel,
  DataTable,
  EmptyState,
  ErrorState,
  Eyebrow,
  RadarGauge,
  SegmentedBar,
  Skeleton,
  StatCard,
  StatusBar,
  StatusChip,
} from "../components/system";

/**
 * Dev-only component gallery (WF-03/WF-09). Fixtures are the real Phase 2–3
 * artifacts, loaded through the artifact layer — no lorem, no fake numbers.
 */
function Section({
  title,
  children,
}: {
  title: string;
  children: React.ReactNode;
}) {
  return (
    <section className="border-t border-border py-10">
      <Eyebrow>{title}</Eyebrow>
      <div className="mt-6">{children}</div>
    </section>
  );
}

export function DevComponents() {
  const metrics = useArtifact("metrics");
  const stats = useArtifact("dataset_stats");
  const deployed =
    metrics.status === "ready"
      ? metrics.data.models.find(
          (m) => m.model_name === metrics.data.selected_model,
        )
      : undefined;

  return (
    <div className="mx-auto max-w-container px-4 py-12 sm:px-6">
      <Eyebrow>Dev only</Eyebrow>
      <h1 className="mt-4 text-4xl font-medium tracking-[-0.02em] text-text">
        Component gallery
      </h1>
      <p className="mt-3 max-w-2xl text-muted">
        Every system component and chart wrapper, rendered with the real
        artifacts from Phase 2–3. This route exists only in development builds.
      </p>

      <Section title="Buttons">
        <div className="flex flex-wrap items-center gap-3">
          <Button variant="primary">Primary</Button>
          <Button variant="outline">Outline</Button>
          <Button variant="ghost">Ghost</Button>
          <Button variant="danger">Danger</Button>
          <Button variant="primary" disabled>
            Disabled
          </Button>
          <Button variant="outline" size="sm">
            Small
          </Button>
          <Button variant="primary" size="lg">
            Large
          </Button>
        </div>
      </Section>

      <Section title="Chips, eyebrow, status bar">
        <div className="flex flex-wrap gap-2">
          <StatusChip tone="success">
            <ShieldCheck size={12} strokeWidth={1.5} aria-hidden />{" "}
            Non-promotion
          </StatusChip>
          <StatusChip tone="danger">
            <ShieldAlert size={12} strokeWidth={1.5} aria-hidden /> Promotion
            detected
          </StatusChip>
          <StatusChip tone="warning">Short text</StatusChip>
          <StatusChip>Neutral</StatusChip>
        </div>
        <Card className="mt-6 overflow-hidden">
          <p className="px-5 py-4 text-sm text-muted">
            Panel body. The status bar below is the thin footer from DESIGN §5.
          </p>
          <StatusBar
            left="Live operational status"
            right="Model loaded · linear_svm · v1"
          />
        </Card>
      </Section>

      <Section title="Stat cards + segmented bar">
        {metrics.status === "ready" && deployed ? (
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            <StatCard
              icon={<Database size={14} strokeWidth={1.5} aria-hidden />}
              label="Test macro-F1"
              value={formatScore(deployed.test.macro_f1)}
              caption={`Linear SVM on ${formatInt(metrics.data.test_size)} held-out texts.`}
              chip="Deployed"
              chipTone="success"
            />
            <StatCard
              label="CV macro-F1"
              value={formatScore(deployed.cv.macro_f1_mean)}
              caption={`± ${formatScore(deployed.cv.macro_f1_std)} across 5 folds, training data only.`}
            />
            <StatCard
              label="Class split (clean)"
              value="5,759 / 3,869"
              caption="Non-promotion / promotion."
              footer={
                <SegmentedBar
                  ariaLabel="Class split: 5,759 non-promotion, 3,869 promotion"
                  segments={[
                    {
                      value: 5759,
                      color: "var(--success)",
                      label: "Non-promotion",
                    },
                    { value: 3869, color: "var(--danger)", label: "Promotion" },
                  ]}
                />
              }
            />
          </div>
        ) : (
          <p className="text-sm text-muted">Loading metrics artifact…</p>
        )}
      </Section>

      <Section title="Radar gauge states">
        <div className="flex flex-wrap gap-8">
          <RadarGauge score={null} state="idle" />
          <RadarGauge score={null} state="analyzing" />
          <RadarGauge score={2.41} probability={0.93} state="promotion" />
          <RadarGauge score={-1.87} probability={0.04} state="non-promotion" />
        </div>
        <p className="mt-4 max-w-xl text-sm text-muted">
          Scores shown are illustrative gauge states; model v2 shows the
          calibrated promotion probability in percent.
        </p>
      </Section>

      <Section title="Crosshair panel">
        <CrosshairPanel className="p-8">
          <Eyebrow>Detector panel (Phase 5)</Eyebrow>
          <p className="mt-3 max-w-xl text-sm text-muted">
            Framed panel with blueprint grid and corner brackets. The textarea
            and verdict column land here in CF-01.
          </p>
        </CrosshairPanel>
      </Section>

      <Section title="Data table — six models">
        {metrics.status === "ready" ? (
          <Card className="overflow-hidden">
            <DataTable
              caption="Cross-validation and test macro-F1 for the six trained models"
              highlightKey={metrics.data.selected_model}
              rowKey={(m) => m.model_name}
              rows={metrics.data.models}
              columns={[
                {
                  key: "model",
                  header: "Model",
                  render: (m) => (
                    <span className="font-mono text-xs">{m.model_name}</span>
                  ),
                },
                {
                  key: "cv",
                  header: "CV macro-F1",
                  align: "right",
                  render: (m) => formatScore(m.cv.macro_f1_mean),
                },
                {
                  key: "test",
                  header: "Test macro-F1",
                  align: "right",
                  render: (m) => formatScore(m.test.macro_f1),
                },
                {
                  key: "recall",
                  header: "Test recall",
                  align: "right",
                  render: (m) => formatScore(m.test.recall),
                },
                {
                  key: "pr",
                  header: "PR-AUC",
                  align: "right",
                  render: (m) =>
                    m.test.pr_auc === null ? "—" : formatScore(m.test.pr_auc),
                },
              ]}
            />
          </Card>
        ) : (
          <Skeleton className="h-48 w-full" />
        )}
      </Section>

      <Section title="Charts">
        {metrics.status === "ready" && stats.status === "ready" && deployed ? (
          <div className="grid gap-6 lg:grid-cols-2">
            <Card className="p-5">
              <BarChart
                title="Test macro-F1 by model"
                valueLabel="Test macro-F1"
                domain={[0.9, 1]}
                data={metrics.data.models.map((m) => ({
                  label: m.model_name.replaceAll("_", " "),
                  value: m.test.macro_f1,
                  color:
                    m.model_name === metrics.data.selected_model
                      ? "var(--chart-1)"
                      : "var(--chart-4)",
                }))}
              />
            </Card>
            <Card className="p-5">
              <GroupedBar
                title="Class by source (clean)"
                series={[
                  {
                    key: "non",
                    label: "Non-promotion",
                    color: "var(--success)",
                  },
                  { key: "promo", label: "Promotion", color: "var(--danger)" },
                ]}
                data={Object.entries(stats.data.source_x_label).map(
                  ([source, counts]) => ({
                    label: source === "hf" ? "HF captions" : "Upload templates",
                    non: counts["0"],
                    promo: counts["1"],
                  }),
                )}
              />
            </Card>
            <Card className="p-5">
              {stats.data.text_len_chars_histogram ? (
                <Histogram
                  title="Text length (characters) by source"
                  bins={stats.data.text_len_chars_histogram.bins}
                  series={Object.entries(
                    stats.data.text_len_chars_histogram.by_source,
                  ).map(([source, counts], i) => ({
                    label: source === "hf" ? "HF captions" : "Upload templates",
                    color: i === 0 ? "var(--chart-2)" : "var(--chart-5)",
                    counts: stats.data.text_len_chars_histogram!.bins.map(
                      (bin) => counts[bin] ?? 0,
                    ),
                  }))}
                />
              ) : null}
            </Card>
            <Card className="p-5">
              <ConfusionMatrix
                title={`Confusion matrix — ${deployed.model_name}, test set`}
                {...deployed.confusion_matrix}
              />
            </Card>
          </div>
        ) : (
          <Skeleton className="h-64 w-full" />
        )}
      </Section>

      <Section title="Empty, error, skeleton">
        <div className="grid gap-4 lg:grid-cols-3">
          <Card>
            <EmptyState
              title="No results yet"
              description="Run a batch analysis and the rows will appear here."
            />
          </Card>
          <Card>
            <ErrorState
              title="Artifacts not found"
              description="model.json failed validation. Predictions are disabled; no fallback is used."
              onRetry={() => metrics.retry()}
            />
          </Card>
          <Card className="flex flex-col gap-3 p-5" aria-busy="true">
            <Skeleton className="h-4 w-24" />
            <Skeleton className="h-10 w-36" />
            <Skeleton className="h-4 w-full" />
            <Skeleton className="h-4 w-2/3" />
          </Card>
        </div>
      </Section>
    </div>
  );
}
