/**
 * Themed Recharts wrappers (WF-09). Grayscale ramp from DESIGN §2;
 * red/green only for class meaning. Every chart ships an accessible text
 * alternative (sr-only summary) — color is never the only channel.
 */
import type { ReactNode } from "react";
import {
  Bar,
  BarChart as ReBarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const AXIS = {
  tick: { fill: "var(--text-faint)", fontSize: 11 },
  axisLine: { stroke: "var(--border)" },
  tickLine: false as const,
};

function ChartShell({
  title,
  summary,
  height = 260,
  children,
}: {
  title: string;
  summary: string;
  height?: number;
  children: ReactNode;
}) {
  return (
    <figure className="m-0">
      <figcaption className="mb-3 text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
        {title}
      </figcaption>
      <div role="img" aria-label={summary}>
        <ResponsiveContainer width="100%" height={height}>
          {children as React.ReactElement}
        </ResponsiveContainer>
      </div>
      <p className="sr-only">{summary}</p>
    </figure>
  );
}

function ThemedTooltip() {
  return (
    <Tooltip
      cursor={{ fill: "var(--surface-2)" }}
      contentStyle={{
        background: "var(--surface-2)",
        border: "1px solid var(--border-strong)",
        borderRadius: "var(--radius-sm)",
        color: "var(--text)",
        fontSize: 12,
      }}
      labelStyle={{ color: "var(--text-muted)" }}
    />
  );
}

export interface BarDatum {
  label: string;
  value: number;
  /** Token color; defaults to the grayscale ramp by position. */
  color?: string;
}

const RAMP = [
  "var(--chart-1)",
  "var(--chart-2)",
  "var(--chart-3)",
  "var(--chart-4)",
  "var(--chart-5)",
  "var(--chart-6)",
];

export function BarChart({
  title,
  data,
  valueLabel,
  domain,
}: {
  title: string;
  data: BarDatum[];
  valueLabel: string;
  domain?: [number, number];
}) {
  const summary = `${title}. ${data
    .map((d) => `${d.label}: ${d.value}`)
    .join(", ")}.`;
  return (
    <ChartShell title={title} summary={summary}>
      <ReBarChart data={data} margin={{ top: 4, right: 8, bottom: 0, left: 0 }}>
        <CartesianGrid stroke="var(--grid-line)" vertical={false} />
        <XAxis
          dataKey="label"
          {...AXIS}
          interval={0}
          angle={-18}
          textAnchor="end"
          height={44}
        />
        <YAxis {...AXIS} domain={domain} width={44} />
        <ThemedTooltip />
        <Bar dataKey="value" name={valueLabel} radius={[2, 2, 0, 0]}>
          {data.map((d, i) => (
            <Cell
              key={d.label}
              fill={d.color ?? RAMP[Math.min(i, RAMP.length - 1)]}
            />
          ))}
        </Bar>
      </ReBarChart>
    </ChartShell>
  );
}

export interface GroupedSeries {
  key: string;
  label: string;
  color: string;
}

export function GroupedBar({
  title,
  data,
  series,
  domain,
}: {
  title: string;
  data: Array<Record<string, string | number>>;
  series: GroupedSeries[];
  domain?: [number, number];
}) {
  const summary = `${title}. ${data
    .map(
      (row) =>
        `${row.label}: ${series.map((s) => `${s.label} ${row[s.key]}`).join(", ")}`,
    )
    .join(". ")}.`;
  return (
    <ChartShell title={title} summary={summary}>
      <ReBarChart data={data} margin={{ top: 4, right: 8, bottom: 0, left: 0 }}>
        <CartesianGrid stroke="var(--grid-line)" vertical={false} />
        <XAxis dataKey="label" {...AXIS} interval={0} />
        <YAxis {...AXIS} domain={domain} width={44} />
        <ThemedTooltip />
        <Legend wrapperStyle={{ fontSize: 11, color: "var(--text-muted)" }} />
        {series.map((s) => (
          <Bar
            key={s.key}
            dataKey={s.key}
            name={s.label}
            fill={s.color}
            radius={[2, 2, 0, 0]}
          />
        ))}
      </ReBarChart>
    </ChartShell>
  );
}

export function Histogram({
  title,
  bins,
  series,
}: {
  title: string;
  bins: string[];
  series: Array<{ label: string; color: string; counts: number[] }>;
}) {
  const data = bins.map((bin, i) => {
    const row: Record<string, string | number> = { label: bin };
    for (const s of series) row[s.label] = s.counts[i] ?? 0;
    return row;
  });
  return (
    <GroupedBar
      title={title}
      data={data}
      series={series.map((s) => ({
        key: s.label,
        label: s.label,
        color: s.color,
      }))}
    />
  );
}

/**
 * Confusion matrix as a 2x2 hairline grid. Correct cells are neutral
 * (white text), errors carry the danger tint — meaning, not decoration.
 */
export function ConfusionMatrix({
  title,
  tn,
  fp,
  fn,
  tp,
}: {
  title: string;
  tn: number;
  fp: number;
  fn: number;
  tp: number;
}) {
  const cells = [
    { label: "True negative", value: tn, error: false },
    { label: "False positive", value: fp, error: true },
    { label: "False negative", value: fn, error: true },
    { label: "True positive", value: tp, error: false },
  ];
  const summary = `${title}. True negative ${tn}, false positive ${fp}, false negative ${fn}, true positive ${tp}.`;
  return (
    <figure className="m-0">
      <figcaption className="mb-3 text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
        {title}
      </figcaption>
      <div
        role="img"
        aria-label={summary}
        className="grid grid-cols-2 overflow-hidden rounded border border-border"
      >
        {cells.map((c) => (
          <div
            key={c.label}
            className={`border-border p-4 odd:border-r [&:nth-child(-n+2)]:border-b ${
              c.error ? "bg-danger-bg" : "bg-surface-2"
            }`}
          >
            <p className="text-[10px] font-medium uppercase tracking-[0.08em] text-faint">
              {c.label}
            </p>
            <p
              className={`tabular mt-1 text-3xl font-medium ${
                c.error ? "text-danger" : "text-text"
              }`}
            >
              {c.value.toLocaleString("en-US")}
            </p>
          </div>
        ))}
      </div>
      <p className="sr-only">{summary}</p>
    </figure>
  );
}
