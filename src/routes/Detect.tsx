import { useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { Eraser, ScanSearch } from "lucide-react";
import { useArtifact } from "../lib/artifacts/useArtifact";
import type { ModelArtifact } from "../lib/artifacts/schema";
import { predict, type Prediction } from "../lib/nlp/classifier";
import { preprocessTrace } from "../lib/nlp/trace";
import { tokenize } from "../lib/nlp/tokenize";
import { formatInt, formatScore } from "../lib/utils";
import { Button } from "../components/ui/button";
import { Card } from "../components/ui/card";
import { Skeleton } from "../components/ui/skeleton";
import {
  CrosshairPanel,
  ErrorState,
  RadarGauge,
  StatusBar,
  StatusChip,
} from "../components/system";
import { PageHeader, PageShell } from "../components/layout/PageHeader";
import { BatchPanel } from "../components/detector/BatchPanel";
import { EXAMPLES, VerdictPanel } from "../components/detector/shared";

const MAX_CHARS = 5000;

function SingleDetector({ model }: { model: ModelArtifact }) {
  const metrics = useArtifact("metrics");
  const [text, setText] = useState("");
  const [result, setResult] = useState<{
    prediction: Prediction;
    shortText: boolean;
  } | null>(null);
  const [showTrace, setShowTrace] = useState(false);

  const wordTokens = useMemo(() => tokenize(text.toLowerCase()).length, [text]);
  const tooLong = text.length > MAX_CHARS;
  const empty = text.trim() === "";
  const modelMetrics = metrics.status === "ready" ? metrics.data : undefined;
  const deployed = modelMetrics?.deployed;
  const deployedMacroF1 =
    deployed && deployed.model_version === model.model_version
      ? deployed.evaluation.test_original.macro_f1
      : (modelMetrics?.v4?.v4.test_original.macro_f1 ??
        modelMetrics?.v2?.v2.test_original.macro_f1 ??
        modelMetrics?.models.find(
          (m) => m.model_name === modelMetrics.selected_model,
        )?.test.macro_f1);

  function analyze() {
    if (empty || tooLong) return;
    // Prediction is pure client-side computation over the loaded
    // artifact: zero network requests (RULES §7.1).
    const prediction = predict(text, model);
    setResult({ prediction, shortText: prediction.tokens.length < 3 });
  }

  function clear() {
    setText("");
    setResult(null);
    setShowTrace(false);
  }

  const trace = useMemo(
    () =>
      result && showTrace ? preprocessTrace(text, model.preprocessing) : null,
    [result, showTrace, text, model],
  );

  return (
    <div className="grid gap-6 lg:grid-cols-[1.15fr_1fr]">
      <CrosshairPanel className="flex flex-col">
        <div className="flex flex-1 flex-col gap-4 p-5 sm:p-6">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
              Examples (hand-written, brands masked)
            </span>
            {EXAMPLES.map((ex) => (
              <button
                key={ex.label}
                type="button"
                onClick={() => {
                  setText(ex.text);
                  setResult(null);
                }}
                className="min-h-[44px] rounded-sm border border-border-strong px-3 text-xs text-muted transition-colors duration-150 hover:bg-surface-2 hover:text-text"
              >
                {ex.label}
              </button>
            ))}
          </div>
          <label
            htmlFor="detect-text"
            className="text-[11px] font-medium uppercase tracking-[0.08em] text-faint"
          >
            Indonesian text to analyze
          </label>
          <textarea
            id="detect-text"
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                e.preventDefault();
                analyze();
              }
            }}
            rows={8}
            placeholder="Paste a caption, comment, or message here…"
            aria-describedby="detect-guards"
            className="w-full flex-1 resize-y rounded border border-border bg-bg p-4 text-base text-text placeholder:text-faint"
          />
          <div
            id="detect-guards"
            className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-faint"
          >
            <span className="tabular">
              {formatInt(text.length)} / {formatInt(MAX_CHARS)} characters
            </span>
            <span className="tabular">{wordTokens} word tokens</span>
            <span>Cmd/Ctrl + Enter to analyze</span>
            {tooLong ? (
              <span role="alert" className="text-danger">
                Over the {formatInt(MAX_CHARS)}-character limit — shorten the
                text to analyze.
              </span>
            ) : !empty && wordTokens < 3 ? (
              <span className="text-warning">
                Very short text, the result may be unreliable.
              </span>
            ) : null}
          </div>
          <div className="flex flex-wrap gap-3">
            <Button
              variant="primary"
              size="lg"
              onClick={analyze}
              disabled={empty || tooLong}
              className="min-h-[44px]"
            >
              <ScanSearch size={16} strokeWidth={1.5} aria-hidden />
              Analyze
            </Button>
            <Button
              variant="outline"
              size="lg"
              onClick={clear}
              disabled={empty && !result}
              className="min-h-[44px]"
            >
              <Eraser size={16} strokeWidth={1.5} aria-hidden />
              Clear
            </Button>
            {result ? (
              <Button
                variant="ghost"
                size="lg"
                onClick={() => setShowTrace((v) => !v)}
                aria-expanded={showTrace}
                className="min-h-[44px]"
              >
                {showTrace ? "Hide" : "Show"} preprocessing trace
              </Button>
            ) : null}
          </div>
          {trace ? (
            <ol className="flex flex-col gap-2 border-t border-border pt-4">
              {trace.map((step) => (
                <li key={step.step} className="text-sm">
                  <span className="font-mono text-xs text-faint">
                    {step.step}
                  </span>
                  <span className="text-muted"> — {step.label}</span>
                  <p className="mt-1 break-words rounded border border-border bg-surface-2 px-3 py-2 font-mono text-xs text-muted">
                    {step.after || "(empty)"}
                    {!step.changed ? (
                      <span className="text-faint"> · unchanged</span>
                    ) : null}
                  </p>
                </li>
              ))}
              <li className="text-xs text-faint">
                Full step-by-step view in the{" "}
                <Link to="/preprocessing" className="text-text underline">
                  Preprocessing Lab
                </Link>
                .
              </li>
            </ol>
          ) : null}
        </div>
        <StatusBar
          left="Inference runs in this browser · zero network calls"
          right={`Model loaded · ${model.model_name} · ${model.model_version ?? "v1"}`}
          tone="success"
        />
      </CrosshairPanel>

      <Card className="p-5 sm:p-6">
        <div className="mb-5 flex flex-wrap items-center gap-2">
          <StatusChip tone="neutral">{model.model_name}</StatusChip>
          <StatusChip tone="neutral">
            {model.preprocessing.profile} preprocessing
          </StatusChip>
          <StatusChip tone="neutral">
            vocab {formatInt(model.vectorizer.terms.length + (model.vectorizer.char_block?.terms.length ?? 0))}
          </StatusChip>
          {deployedMacroF1 !== undefined ? (
            <StatusChip tone="neutral">
              test macro-F1 {formatScore(deployedMacroF1)}
            </StatusChip>
          ) : null}
          <span className="text-xs text-faint">
            trained {model.trained_at.slice(0, 10)}
          </span>
        </div>
        {result ? (
          <VerdictPanel
            prediction={result.prediction}
            shortText={result.shortText}
          />
        ) : (
          <div className="flex flex-col items-center gap-4 py-10 text-center">
            <RadarGauge score={null} state="idle" size={150} />
            <p className="text-sm text-muted">Paste a text to analyze</p>
            <p className="max-w-sm text-xs text-faint">
              The verdict, calibrated promotion probability, and the n-grams behind it appear here.
              Your text is never sent anywhere.
            </p>
          </div>
        )}
      </Card>
    </div>
  );
}

export function Detect() {
  const model = useArtifact("model");
  const [params, setParams] = useSearchParams();
  const tab = params.get("tab") === "batch" ? "batch" : "single";

  return (
    <PageShell>
      <PageHeader
        eyebrow="Detector"
        title="Text classification in your browser"
        description="Paste an Indonesian text and the trained Linear SVM returns a verdict, a calibrated promotion probability, and the n-grams that pushed it each way — computed entirely in this browser, with zero network calls during prediction."
      >
        <div
          role="tablist"
          aria-label="Detector mode"
          className="mt-6 inline-flex rounded border border-border-strong p-1"
        >
          {(
            [
              ["single", "Single text"],
              ["batch", "Batch CSV"],
            ] as const
          ).map(([value, label]) => (
            <button
              key={value}
              role="tab"
              aria-selected={tab === value}
              onClick={() =>
                setParams(value === "batch" ? { tab: "batch" } : {})
              }
              className={`min-h-[44px] rounded-sm px-4 text-sm font-medium transition-colors duration-150 ${
                tab === value
                  ? "bg-primary text-primary-fg"
                  : "text-muted hover:text-text"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </PageHeader>

      {model.status === "loading" ? (
        <Card className="flex flex-col gap-4 p-6" aria-busy="true">
          <p className="text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
            Loading model…
          </p>
          <Skeleton className="h-8 w-56" />
          <Skeleton className="h-48 w-full" />
          <StatusBar left="Status" right="Loading model…" tone="warning" />
        </Card>
      ) : model.status === "error" ? (
        <Card>
          <ErrorState
            title="Model failed to load. Predictions are disabled."
            description={`${model.error.message}. There is no fallback classifier — fix the artifact and retry.`}
            onRetry={model.retry}
          />
          <StatusBar left="Status" right="Model not loaded" tone="danger" />
        </Card>
      ) : tab === "batch" ? (
        <BatchPanel model={model.data} />
      ) : (
        <SingleDetector model={model.data} />
      )}
    </PageShell>
  );
}
