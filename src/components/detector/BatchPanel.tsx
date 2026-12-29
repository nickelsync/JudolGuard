import { useMemo, useRef, useState } from "react";
import { Download, FileUp } from "lucide-react";
import type { ModelArtifact } from "../../lib/artifacts/schema";
import {
  BATCH_MAX_BYTES,
  BATCH_MAX_ROWS,
  summarizeBatch,
  type BatchResult,
} from "../../lib/batch";
import { downloadCsv, parseCsv, toCsv, type ParsedCsv } from "../../lib/csv";
import { Button } from "../ui/button";
import { Card } from "../ui/card";
import { DataTable, EmptyState, StatusChip } from "../system";
import type { BatchMessage, BatchRequest } from "../../workers/batch.worker";
import { Disclaimer } from "./shared";

type SortKey = "index" | "score-desc" | "score-asc";
type Filter = "all" | "promotion" | "non-promotion";

/**
 * Batch detection (CF-03): CSV parsed in-browser, column picker,
 * predictions in a Web Worker with progress, safe CSV export.
 * User text never leaves the browser (RULES §7).
 */
export function BatchPanel({ model }: { model: ModelArtifact }) {
  const [parsed, setParsed] = useState<ParsedCsv | null>(null);
  const [fileName, setFileName] = useState("");
  const [column, setColumn] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState<{
    done: number;
    total: number;
  } | null>(null);
  const [results, setResults] = useState<BatchResult[]>([]);
  const [filter, setFilter] = useState<Filter>("all");
  const [sort, setSort] = useState<SortKey>("index");
  const workerRef = useRef<Worker | null>(null);

  const summary = useMemo(() => summarizeBatch(results), [results]);
  const visible = useMemo(() => {
    const filtered = results.filter(
      (r) =>
        filter === "all" ||
        (filter === "promotion" ? r.label === 1 : r.label === 0),
    );
    return [...filtered].sort((a, b) =>
      sort === "score-desc"
        ? b.score - a.score
        : sort === "score-asc"
          ? a.score - b.score
          : a.index - b.index,
    );
  }, [results, filter, sort]);

  async function onFile(file: File) {
    setError(null);
    setResults([]);
    setProgress(null);
    if (file.size > BATCH_MAX_BYTES) {
      setError(
        `File is ${(file.size / 1024 / 1024).toFixed(1)} MB; the limit is 5 MB.`,
      );
      return;
    }
    const text = await file.text();
    const csv = parseCsv(text);
    if (csv.headers.length === 0) {
      setError("Could not find a header row in this CSV.");
      return;
    }
    if (csv.rows.length === 0) {
      setError("The CSV has a header but no data rows.");
      return;
    }
    if (csv.rows.length > BATCH_MAX_ROWS) {
      setError(
        `The CSV has ${csv.rows.length.toLocaleString("en-US")} rows; the limit is 5,000.`,
      );
      return;
    }
    setParsed(csv);
    setFileName(file.name);
    const guess =
      csv.headers.find((h) => /text|caption|content|isi/i.test(h)) ??
      csv.headers[0];
    setColumn(guess);
  }

  function run() {
    if (!parsed || !column) return;
    setError(null);
    setResults([]);
    setRunning(true);
    const texts = parsed.rows.map((r) => r[column] ?? "");
    setProgress({ done: 0, total: texts.length });
    workerRef.current?.terminate();
    const worker = new Worker(
      new URL("../../workers/batch.worker.ts", import.meta.url),
      { type: "module" },
    );
    workerRef.current = worker;
    worker.onmessage = (e: MessageEvent<BatchMessage>) => {
      const msg = e.data;
      if (msg.type === "progress") {
        setProgress({ done: msg.done, total: msg.total });
        setResults((prev) => [...prev, ...msg.results]);
      } else if (msg.type === "done") {
        setRunning(false);
        worker.terminate();
      } else {
        setRunning(false);
        setError(`Batch worker failed: ${msg.message}`);
        worker.terminate();
      }
    };
    worker.onerror = (e) => {
      setRunning(false);
      setError(`Batch worker failed: ${e.message}`);
    };
    const request: BatchRequest = { type: "run", model, texts };
    worker.postMessage(request);
  }

  function exportResults() {
    const csv = toCsv(
      ["row", "text", "predicted_label", "verdict", "promotion_probability", "model_score", "top_term"],
      [...results]
        .sort((a, b) => a.index - b.index)
        .map((r) => [
          r.index + 1,
          r.text,
          r.label,
          r.label === 1 ? "PROMOTION" : "NON-PROMOTION",
          r.probability === null ? "" : Number(r.probability.toFixed(6)),
          Number(r.score.toFixed(6)),
          r.topTerm ?? "",
        ]),
    );
    downloadCsv("judolguard-batch-results.csv", csv);
  }

  return (
    <div className="flex flex-col gap-6">
      <Card className="p-5 sm:p-6">
        <div className="flex flex-wrap items-end gap-4">
          <div>
            <label
              htmlFor="batch-file"
              className="text-[11px] font-medium uppercase tracking-[0.08em] text-faint"
            >
              CSV file (max 5 MB, 5,000 rows, header required)
            </label>
            <input
              id="batch-file"
              type="file"
              accept=".csv,text/csv"
              className="mt-2 block min-h-[44px] text-sm text-muted file:mr-3 file:min-h-[44px] file:cursor-pointer file:rounded file:border file:border-outline/60 file:bg-transparent file:px-4 file:text-sm file:text-text hover:file:bg-surface-2"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) void onFile(file);
              }}
            />
          </div>
          {parsed ? (
            <>
              <div>
                <label
                  htmlFor="batch-column"
                  className="text-[11px] font-medium uppercase tracking-[0.08em] text-faint"
                >
                  Text column
                </label>
                <select
                  id="batch-column"
                  value={column}
                  onChange={(e) => setColumn(e.target.value)}
                  className="mt-2 block min-h-[44px] rounded border border-border-strong bg-surface-2 px-3 text-sm text-text"
                >
                  {parsed.headers.map((h) => (
                    <option key={h} value={h}>
                      {h}
                    </option>
                  ))}
                </select>
              </div>
              <Button
                variant="primary"
                size="lg"
                onClick={run}
                disabled={running}
                className="min-h-[44px]"
              >
                <FileUp size={16} strokeWidth={1.5} aria-hidden />
                {running ? "Processing…" : "Run batch"}
              </Button>
            </>
          ) : null}
        </div>
        {parsed ? (
          <p className="mt-3 text-sm text-muted">
            {fileName}: {parsed.rows.length.toLocaleString("en-US")} rows,{" "}
            {parsed.headers.length} columns ({parsed.headers.join(", ")}).
            Parsed locally; nothing is uploaded.
          </p>
        ) : (
          <p className="mt-3 text-sm text-muted">
            Upload a CSV, pick the text column, and the trained model scores
            every row in a Web Worker so the page stays responsive.
          </p>
        )}
        {error ? (
          <p
            role="alert"
            className="mt-3 rounded border border-danger/40 bg-danger-bg px-3 py-2 text-sm text-danger"
          >
            {error}
          </p>
        ) : null}
        {progress ? (
          <div className="mt-4">
            <div
              role="progressbar"
              aria-valuemin={0}
              aria-valuemax={progress.total}
              aria-valuenow={progress.done}
              aria-label={`Batch progress: ${progress.done} of ${progress.total} rows`}
              className="h-2 overflow-hidden rounded-sm bg-surface-3"
            >
              <div
                className="h-full bg-primary transition-[width] duration-150"
                style={{
                  width: `${progress.total ? (progress.done / progress.total) * 100 : 0}%`,
                }}
              />
            </div>
            <p className="tabular mt-2 text-xs text-faint">
              {progress.done.toLocaleString("en-US")} /{" "}
              {progress.total.toLocaleString("en-US")} rows
              {running ? " · worker running" : " · done"}
            </p>
          </div>
        ) : null}
      </Card>

      {results.length > 0 ? (
        <Card className="overflow-hidden">
          <div className="flex flex-wrap items-center gap-3 border-b border-border px-5 py-4">
            <p className="tabular text-sm text-text">
              {summary.total.toLocaleString("en-US")} scored ·{" "}
              <span className="text-danger">
                {summary.promotion.toLocaleString("en-US")} promotion
              </span>{" "}
              ·{" "}
              <span className="text-success">
                {summary.nonPromotion.toLocaleString("en-US")} non-promotion
              </span>
            </p>
            <div className="ml-auto flex flex-wrap items-center gap-3">
              <label className="flex items-center gap-2 text-xs text-muted">
                Filter
                <select
                  value={filter}
                  onChange={(e) => setFilter(e.target.value as Filter)}
                  className="min-h-[44px] rounded border border-border-strong bg-surface-2 px-2 text-sm text-text"
                >
                  <option value="all">All</option>
                  <option value="promotion">Promotion</option>
                  <option value="non-promotion">Non-promotion</option>
                </select>
              </label>
              <label className="flex items-center gap-2 text-xs text-muted">
                Sort
                <select
                  value={sort}
                  onChange={(e) => setSort(e.target.value as SortKey)}
                  className="min-h-[44px] rounded border border-border-strong bg-surface-2 px-2 text-sm text-text"
                >
                  <option value="index">Row order</option>
                  <option value="score-desc">Score, high first</option>
                  <option value="score-asc">Score, low first</option>
                </select>
              </label>
              <Button
                variant="outline"
                onClick={exportResults}
                disabled={running}
                className="min-h-[44px]"
              >
                <Download size={16} strokeWidth={1.5} aria-hidden />
                Export CSV
              </Button>
            </div>
          </div>
          {visible.length === 0 ? (
            <EmptyState
              title="No rows match this filter"
              description="Try a different verdict filter."
            />
          ) : (
            <div className="max-h-[520px] overflow-auto">
              <DataTable
                caption="Batch prediction results"
                rows={visible.slice(0, 500)}
                rowKey={(r) => String(r.index)}
                columns={[
                  {
                    key: "row",
                    header: "Row",
                    align: "right",
                    render: (r) => r.index + 1,
                  },
                  {
                    key: "text",
                    header: "Text",
                    render: (r) => (
                      <span className="block max-w-[420px] truncate text-text">
                        {r.text || "(empty)"}
                      </span>
                    ),
                  },
                  {
                    key: "verdict",
                    header: "Verdict",
                    render: (r) => (
                      <StatusChip tone={r.label === 1 ? "danger" : "success"}>
                        {r.label === 1 ? "Promotion" : "Non-promotion"}
                      </StatusChip>
                    ),
                  },
                  {
                    key: "probability",
                    header: "Promotion probability",
                    align: "right",
                    render: (r) => (
                      <span className="font-mono">
                        {r.probability === null
                          ? "—"
                          : `${(r.probability * 100).toFixed(1)}%`}
                      </span>
                    ),
                  },
                  {
                    key: "score",
                    header: "Model score",
                    align: "right",
                    render: (r) => (
                      <span className="font-mono">
                        {r.score >= 0 ? "+" : ""}
                        {r.score.toFixed(3)}
                      </span>
                    ),
                  },
                  {
                    key: "top",
                    header: "Top term",
                    render: (r) => (
                      <span className="font-mono text-xs">
                        {r.topTerm ?? "—"}
                      </span>
                    ),
                  },
                ]}
              />
            </div>
          )}
          {visible.length > 500 ? (
            <p className="border-t border-border px-5 py-3 text-xs text-faint">
              Showing the first 500 of {visible.length.toLocaleString("en-US")}{" "}
              matching rows; the CSV export contains all of them.
            </p>
          ) : null}
        </Card>
      ) : null}

      <Disclaimer />
    </div>
  );
}
