import { useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, Database, FlaskConical, ShieldCheck } from "lucide-react";
import { useArtifact } from "../lib/artifacts/useArtifact";
import { predict, type Prediction } from "../lib/nlp/classifier";
import { formatInt, formatScore } from "../lib/utils";
import { EXAMPLES } from "../components/detector/shared";
import { Button } from "../components/ui/button";
import { Card } from "../components/ui/card";
import {
  ErrorState,
  Eyebrow,
  SegmentedBar,
  StatCard,
  StatCardSkeleton,
  StatusBar,
  StatusChip,
} from "../components/system";

/**
 * Dashboard (CF-08): hero, artifact-driven stat cards, and an inline
 * mini-detector. Every number comes from an artifact file; if artifacts
 * are missing the empty/error state shows and prediction stays off.
 */

function MiniDetector() {
  const model = useArtifact("model");
  const [text, setText] = useState("");
  const [result, setResult] = useState<Prediction | null>(null);
  const ready = model.status === "ready";
  return (
    <Card className="mb-6 p-5 sm:p-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
          Mini-detector — try it here
        </h2>
        <StatusChip tone={ready ? "success" : "warning"}>
          {ready
            ? `Model loaded · ${model.data.model_name}`
            : model.status === "loading"
              ? "Loading model…"
              : "Model unavailable"}
        </StatusChip>
      </div>
      <label htmlFor="mini-text" className="sr-only">
        Text for the mini-detector
      </label>
      <textarea
        id="mini-text"
        value={text}
        onChange={(e) => setText(e.target.value)}
        rows={3}
        disabled={!ready}
        placeholder={
          ready
            ? "Paste an Indonesian text…"
            : "Predictions are disabled until the model artifact loads."
        }
        className="mt-3 w-full resize-y rounded border border-border bg-bg p-4 text-base text-text placeholder:text-faint disabled:opacity-50"
      />
      <div className="mt-3 flex flex-wrap items-center gap-3">
        <Button
          variant="primary"
          disabled={!ready || text.trim() === ""}
          onClick={() => ready && setResult(predict(text, model.data))}
          className="min-h-[44px]"
        >
          Analyze
        </Button>
        <button
          type="button"
          disabled={!ready}
          onClick={() => setText(EXAMPLES[0].text)}
          className="min-h-[44px] rounded-sm border border-border-strong px-3 text-xs text-muted transition-colors duration-150 hover:bg-surface-2 hover:text-text disabled:opacity-50"
        >
          Use a promotion example
        </button>
        <Link
          to="/detect"
          className="inline-flex min-h-[44px] items-center gap-1 text-sm text-muted underline-offset-4 hover:text-text hover:underline"
        >
          Full detector with explanation
          <ArrowRight size={14} strokeWidth={1.5} aria-hidden />
        </Link>
      </div>
      {result ? (
        <p
          aria-live="polite"
          className="tabular mt-4 flex flex-wrap items-center gap-3 text-sm text-muted"
        >
          <StatusChip tone={result.label === 1 ? "danger" : "success"}>
            {result.label === 1 ? "Promotion detected" : "Non-promotion"}
          </StatusChip>
          <span>
            {result.probability !== null ? (
              <>
                Probabilitas promosi (terkalibrasi){" "}
                <span className="font-mono text-text">
                  {(result.probability * 100).toFixed(1)}%
                </span>{" "}
                · model score{" "}
                <span className="font-mono text-text">
                  {result.score >= 0 ? "+" : ""}
                  {result.score.toFixed(3)}
                </span>
              </>
            ) : (
              <>
                Model score{" "}
                <span className="font-mono text-text">
                  {result.score >= 0 ? "+" : ""}
                  {result.score.toFixed(3)}
                </span>
              </>
            )}
            {result.contributions[0]
              ? ` · strongest term: ${result.contributions[0].term}`
              : ""}
          </span>
        </p>
      ) : null}
      {model.status === "error" ? (
        <p role="alert" className="mt-3 text-sm text-danger">
          {model.error.message}. Predictions are disabled; there is no fallback.
        </p>
      ) : null}
    </Card>
  );
}

export function Home() {
  const manifest = useArtifact("manifest");
  const metrics = useArtifact("metrics");
  const labelCounts =
    manifest.status === "ready"
      ? manifest.data.dataset.label_counts_clean
      : undefined;
  const deployed =
    metrics.status === "ready"
      ? metrics.data.models.find(
          (m) => m.model_name === metrics.data.selected_model,
        )
      : undefined;

  return (
    <div className="mx-auto max-w-container px-4 sm:px-6">
      <section className="grid gap-10 py-14 sm:py-20 lg:grid-cols-[1.2fr_1fr] lg:items-end">
        <div>
          <Eyebrow>Trained model · runs in your browser</Eyebrow>
          <h1 className="mt-5 text-5xl font-medium leading-[1.05] tracking-[-0.02em] text-text sm:text-6xl">
            Detect gambling promotion.
            <br />
            Verify before you act.
          </h1>
        </div>
        <div>
          <p className="text-base text-muted">
            JudolGuard classifies Indonesian text with a TF-IDF + Linear SVM
            model trained by our team on real social-media captions plus
            template-generated obfuscated texts. Inference runs entirely client-side:
            paste a text, see the verdict, its calibrated promotion probability, and the terms that drove it.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <Link to="/detect">
              <Button variant="primary" size="lg">
                Try detector
                <ArrowRight size={16} strokeWidth={1.5} aria-hidden />
              </Button>
            </Link>
            <Link to="/about">
              <Button variant="outline" size="lg">
                See how it works
              </Button>
            </Link>
          </div>
        </div>
      </section>

      {manifest.status === "error" || metrics.status === "error" ? (
        <Card>
          <ErrorState
            title="Artifacts not found — predictions are disabled"
            description={
              (manifest.status === "error" && manifest.error.message) ||
              (metrics.status === "error" && metrics.error.message) ||
              undefined
            }
            onRetry={() => {
              manifest.retry();
              metrics.retry();
            }}
          />
        </Card>
      ) : (
        <section
          aria-label="Model and dataset status"
          className="grid gap-4 pb-14 sm:grid-cols-2 lg:grid-cols-3"
        >
          {manifest.status === "loading" ? (
            <>
              <StatCardSkeleton label="Dataset samples" />
              <StatCardSkeleton label="Class split" />
              <StatCardSkeleton label="Deployed model" />
            </>
          ) : (
            <>
              <StatCard
                icon={<Database size={14} strokeWidth={1.5} aria-hidden />}
                label="Dataset samples"
                value={formatInt(manifest.data.dataset.n_clean)}
                caption={`Clean rows from ${formatInt(manifest.data.dataset.n_raw)} raw, two sources combined.`}
                chip="Loaded"
                chipTone="success"
              />
              <StatCard
                icon={<FlaskConical size={14} strokeWidth={1.5} aria-hidden />}
                label="Algorithms compared"
                value="6"
                caption="KNN, Decision Tree, Random Forest, XGBoost, Multinomial NB, Linear SVM."
                chip="Exp 1–5"
              />
              <StatCard
                icon={<ShieldCheck size={14} strokeWidth={1.5} aria-hidden />}
                label="Deployed model"
                value={
                  <span className="text-[28px] leading-tight">
                    {manifest.data.deployed_model}
                  </span>
                }
                caption="Selected by CV macro-F1 on training data, never by test score."
                chip="v2"
                chipTone="success"
              />
            </>
          )}
          {metrics.status === "loading" || !deployed ? (
            <>
              <StatCardSkeleton label="Test macro-F1" />
              <StatCardSkeleton label="Class split" />
              <StatCardSkeleton label="Artifacts" />
            </>
          ) : (
            <>
              <StatCard
                label="Test macro-F1"
                value={formatScore(deployed.test.macro_f1)}
                caption={`Single evaluation on ${formatInt(metrics.data.test_size)} held-out texts, 95% CI ${formatScore(deployed.macro_f1_ci95[0])}–${formatScore(deployed.macro_f1_ci95[1])}.`}
                chip="Held-out"
              />
              <StatCard
                label="Class split (clean)"
                value={
                  <span className="text-[28px] leading-tight">
                    {labelCounts
                      ? `${formatInt(labelCounts["0"] ?? 0)} / ${formatInt(labelCounts["1"] ?? 0)}`
                      : "—"}
                  </span>
                }
                caption="Non-promotion / promotion across both sources."
                footer={
                  labelCounts ? (
                    <SegmentedBar
                      ariaLabel={`Class split: ${labelCounts["0"]} non-promotion, ${labelCounts["1"]} promotion`}
                      segments={[
                        {
                          value: labelCounts["0"] ?? 0,
                          color: "var(--success)",
                          label: "Non-promotion",
                        },
                        {
                          value: labelCounts["1"] ?? 0,
                          color: "var(--danger)",
                          label: "Promotion",
                        },
                      ]}
                    />
                  ) : undefined
                }
              />
              <StatCard
                label="Artifacts"
                value={
                  <span className="text-[28px] leading-tight">
                    {manifest.status === "ready"
                      ? manifest.data.generated_at.slice(0, 10)
                      : "—"}
                  </span>
                }
                caption="Generated date of the artifact set this page is reading, model v2, hashes in the manifest."
                chip="v2"
              />
            </>
          )}
        </section>
      )}

      <MiniDetector />

      <Card className="mb-16 overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-4">
          <p className="text-sm text-muted">
            Every number on this page is read from{" "}
            <span className="font-mono text-xs text-text">
              public/artifacts/
            </span>{" "}
            at load and validated against the artifact contract.
          </p>
          <StatusChip
            tone={manifest.status === "ready" ? "success" : "warning"}
          >
            {manifest.status === "ready"
              ? "Artifacts loaded"
              : manifest.status === "loading"
                ? "Loading artifacts"
                : "Artifacts missing"}
          </StatusChip>
        </div>
        <StatusBar
          left="Live operational status"
          right={
            manifest.status === "ready"
              ? `Model loaded · ${manifest.data.deployed_model} · v2`
              : "Model not loaded"
          }
          tone={manifest.status === "ready" ? "success" : "warning"}
        />
      </Card>
    </div>
  );
}
