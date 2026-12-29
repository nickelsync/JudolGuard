import { AlertTriangle, ShieldAlert, ShieldCheck } from "lucide-react";
import type { Prediction } from "../../lib/nlp/classifier";
import { explain } from "../../lib/nlp/explain";
import { RadarGauge } from "../system/RadarGauge";
import { StatusChip } from "../system/primitives";

/**
 * Hand-written example chips (RULES §5.5): generic, brands masked,
 * never copied from the dataset. Verdicts verified against the
 * deployed model before shipping.
 */
export const EXAMPLES: Array<{ label: string; text: string }> = [
  {
    label: "Promotion example",
    text: "Promo member baru di [SITUS]: deposit kecil, bonus new member, garansi kekalahan, klaim sekarang juga!",
  },
  {
    label: "Obfuscated example",
    text: "m0d4l kecil bisa wede berkali-kali, daftar sekarang di [SITUS] dan klaim bonus hariannya",
  },
  {
    label: "Everyday example",
    text: "Besok pagi kita latihan futsal di lapangan kampus, jangan lupa bawa air minum dan sepatu cadangan.",
  },
  {
    label: "Anti-gambling example",
    text: "Jangan main judi online, itu merugikan dan bisa membuat kecanduan. Laporkan akun promosinya.",
  },
];

export const DISCLAIMER =
  "Model prediction from a classifier trained on Facebook/TikTok/X captions plus template-generated obfuscated texts. It is not legal evidence, is not validated for WhatsApp/SMS or unseen real-world wording, and human review is needed before acting on any prediction.";

export function Disclaimer() {
  return (
    <p className="flex gap-2 text-xs leading-relaxed text-faint">
      <AlertTriangle
        size={14}
        strokeWidth={1.5}
        className="mt-0.5 shrink-0 text-warning"
        aria-hidden
      />
      <span>{DISCLAIMER}</span>
    </p>
  );
}

/** Margin bar for the SVM decision value (RULES §6): never a probability. */
export function MarginBar({ score }: { score: number }) {
  // Display scale only: clamp the margin to ±2 for the bar position.
  const clamped = Math.max(-2, Math.min(2, score));
  const pct = ((clamped + 2) / 4) * 100;
  return (
    <div>
      <div
        role="img"
        aria-label={`Model score ${score.toFixed(3)}; ${
          score > 0
            ? "positive, promotion side"
            : "negative, non-promotion side"
        } of the decision boundary at 0`}
        className="relative h-2 rounded-sm bg-surface-3"
      >
        <span
          aria-hidden
          className="absolute left-1/2 top-[-3px] h-[14px] w-px bg-border-strong"
        />
        <span
          aria-hidden
          className={`absolute top-[-3px] h-[14px] w-[3px] rounded-[1px] ${
            score > 0 ? "bg-danger" : "bg-success"
          }`}
          style={{ left: `calc(${pct}% - 1px)` }}
        />
      </div>
      <div className="mt-1.5 flex justify-between text-[10px] uppercase tracking-[0.08em] text-faint">
        <span>Non-promotion side</span>
        <span>0</span>
        <span>Promotion side</span>
      </div>
    </div>
  );
}

/**
 * Cleaned text with the top contributing n-grams highlighted
 * (red underline = pushes toward promotion, green = non-promotion).
 * Rendered as React text nodes only — never innerHTML (RULES §7.5).
 */
export function HighlightedText({ prediction }: { prediction: Prediction }) {
  const { spans } = explain(prediction, 8);
  const text = prediction.cleaned;
  if (!text) {
    return <p className="text-sm text-faint">(empty after preprocessing)</p>;
  }
  // Resolve overlaps: keep the strongest span covering each position.
  const marks = new Array<number | null>(text.length).fill(null);
  for (const span of [...spans].sort(
    (a, b) => Math.abs(b.value) - Math.abs(a.value),
  )) {
    for (let i = span.start; i < span.end; i++) {
      if (marks[i] === null) marks[i] = span.value;
    }
  }
  const parts: Array<{ text: string; value: number | null }> = [];
  let start = 0;
  for (let i = 1; i <= text.length; i++) {
    if (i === text.length || marks[i] !== marks[start]) {
      parts.push({ text: text.slice(start, i), value: marks[start] });
      start = i;
    }
  }
  return (
    <p className="break-words font-mono text-[13px] leading-relaxed text-muted">
      {parts.map((part, i) =>
        part.value === null ? (
          <span key={i}>{part.text}</span>
        ) : (
          <mark
            key={i}
            title={`${part.text}: ${part.value >= 0 ? "+" : ""}${part.value.toFixed(3)}`}
            className={
              part.value >= 0
                ? "bg-danger-bg text-text underline decoration-danger decoration-2 underline-offset-4"
                : "bg-success-bg text-text underline decoration-success decoration-2 underline-offset-4"
            }
          >
            {part.text}
          </mark>
        ),
      )}
    </p>
  );
}

/** Verdict panel (CF-02): gauge, chip, margin, why, disclaimer. */
export function VerdictPanel({
  prediction,
  shortText,
}: {
  prediction: Prediction;
  shortText: boolean;
}) {
  const promotion = prediction.label === 1;
  const { top, legend } = explain(prediction, 5);
  return (
    <div aria-live="polite" className="flex flex-col gap-5">
      <div className="flex flex-wrap items-center gap-6">
        <RadarGauge
          score={prediction.score}
          probability={prediction.probability}
          state={promotion ? "promotion" : "non-promotion"}
          size={150}
        />
        <div className="min-w-[220px] flex-1">
          <StatusChip tone={promotion ? "danger" : "success"}>
            {promotion ? (
              <ShieldAlert size={12} strokeWidth={1.5} aria-hidden />
            ) : (
              <ShieldCheck size={12} strokeWidth={1.5} aria-hidden />
            )}
            {promotion ? "Promotion detected" : "Non-promotion"}
          </StatusChip>
          <p className="mt-3 text-sm text-muted">
            {promotion
              ? "This text resembles online gambling promotion in the training data."
              : "This text does not resemble gambling promotion in the training data."}
          </p>
          {prediction.probability !== null ? (
            <>
              <p className="tabular mt-3 text-sm text-text">
                Probabilitas promosi (terkalibrasi){" "}
                <span className="font-mono">
                  {(prediction.probability * 100).toFixed(1)}%
                </span>
              </p>
              <p className="mt-1 text-xs text-faint">
                Calibrated promotion probability (Platt scaling on out-of-fold
                training scores). This is not accuracy — accuracy is a
                dataset-level metric shown on the Models page.
              </p>
            </>
          ) : null}
          <p className="tabular mt-3 text-sm text-muted">
            Model score{" "}
            <span className="font-mono">
              {prediction.score >= 0 ? "+" : ""}
              {prediction.score.toFixed(3)}
            </span>{" "}
            <span className="text-xs text-faint">
              (SVM margin; positive = promotion side)
            </span>
          </p>
          <div className="mt-4">
            <MarginBar score={prediction.score} />
          </div>
        </div>
      </div>

      {shortText ? (
        <p
          role="alert"
          className="flex items-center gap-2 rounded border border-warning/40 bg-warning-bg px-3 py-2 text-sm text-warning"
        >
          <AlertTriangle size={16} strokeWidth={1.5} aria-hidden />
          Very short text, the result may be unreliable.
        </p>
      ) : null}

      <div>
        <h3 className="text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
          Why this verdict — cleaned text, strongest terms highlighted
        </h3>
        <div className="mt-2 rounded border border-border bg-surface-2 p-3">
          <HighlightedText prediction={prediction} />
        </div>
        <ul className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-xs text-muted">
          {legend.map((item) => (
            <li key={item.direction} className="flex items-center gap-2">
              <span
                aria-hidden
                className={`inline-block h-[3px] w-5 ${
                  item.direction === "promotion" ? "bg-danger" : "bg-success"
                }`}
              />
              {item.label}
            </li>
          ))}
        </ul>
      </div>

      <div>
        <h3 className="text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
          Top contributing n-grams
        </h3>
        {top.length === 0 ? (
          <p className="mt-2 text-sm text-muted">
            No vocabulary terms matched, so the score is the model intercept
            alone ({prediction.bias.toFixed(3)}).
          </p>
        ) : (
          <ul className="mt-2 divide-y divide-border rounded border border-border">
            {top.map((c) => (
              <li
                key={`${c.kind}:${c.term}`}
                className="flex items-center justify-between gap-4 px-3 py-2 font-mono text-[13px]"
              >
                <span className="break-all text-text">
                  {c.kind === "char" ? (
                    <>
                      <span className="text-faint">char:</span>
                      {JSON.stringify(c.term)}
                    </>
                  ) : (
                    c.term
                  )}
                </span>
                <span
                  className={`tabular shrink-0 ${
                    c.value >= 0 ? "text-danger" : "text-success"
                  }`}
                >
                  {c.value >= 0 ? "+" : ""}
                  {c.value.toFixed(3)}
                </span>
              </li>
            ))}
          </ul>
        )}
        <p className="mt-2 text-xs text-faint">
          Contributions are model weights × TF-IDF for this text; they sum with
          the intercept to the model score. Display only — no word list decides
          the verdict.
        </p>
      </div>

      <Disclaimer />
    </div>
  );
}
