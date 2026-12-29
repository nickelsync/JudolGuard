import { ArrowRight } from "lucide-react";
import { useArtifact } from "../lib/artifacts/useArtifact";
import type { Manifest } from "../lib/artifacts/schema";
import { formatInt } from "../lib/utils";
import { Card } from "../components/ui/card";
import { ArtifactGate } from "../components/system/ArtifactGate";
import { StatusChip } from "../components/system";
import { PageHeader, PageShell } from "../components/layout/PageHeader";

const PIPELINE = [
  {
    step: "Data audit",
    detail:
      "Two sources merged and audited before any split: real Facebook/TikTok/X captions plus template-generated obfuscated texts. Duplicates and one conflicting-label group logged, not silently dropped.",
  },
  {
    step: "Split once",
    detail:
      "80/20 stratified by label × source, seed 42. The test set stays untouched until one final evaluation after model selection.",
  },
  {
    step: "P-full preprocessing",
    detail:
      "NFKC, homoglyph and leet mapping, separator joining, URL/mention tokens, stopword removal with negations kept — form normalization only, never keyword matching.",
  },
  {
    step: "TF-IDF (uni + bigram)",
    detail:
      "Vocabulary and IDF fit inside each CV fold on training data only, so no leakage from validation or test rows.",
  },
  {
    step: "Six trained algorithms",
    detail:
      "KNN, Decision Tree, Random Forest, XGBoost, Multinomial NB, and Linear SVM under identical conditions, tuned by CV macro-F1.",
  },
  {
    step: "Export + parity",
    detail:
      "The selected Linear SVM is exported to JSON and re-implemented in TypeScript; golden parity cases must match Python labels exactly, with score difference ≤ 1e-5 (see the parity test).",
  },
  {
    step: "Browser inference",
    detail:
      "Prediction runs entirely on this device. Text never leaves the browser, and a missing or invalid model artifact disables prediction instead of falling back to a heuristic.",
  },
];

const LIMITATIONS = [
  "The output is a model prediction, not legal evidence. Human review is needed before acting on any verdict.",
  "Training captions come from Facebook/TikTok/X only, combined with synthetic template-generated obfuscated texts. Results are scoped to these datasets under this protocol.",
  "The model is not validated for WhatsApp/SMS, other platforms, or unseen real-world wording and slang.",
  "Generalization drops on distributions the model has not seen: unseen platform, unseen templates, and cross-source transfer all score well below the headline test figure (see Experiments, Exp 4).",
  "Short or brand-only texts carry almost no signal and are the most common misses; very short inputs are flagged as unreliable in the Detector.",
  "Template-generated texts are synthetic. A perfect score on that subset does not prove real-world performance.",
  "Model v2 shows a calibrated promotion probability (Platt scaling fit on out-of-fold training scores) beside the raw SVM margin. The percentage is a per-text probability estimate, not accuracy, and calibration quality (Brier/ECE) is reported with the model.",
];

function AboutBody({ manifest }: { manifest: Manifest }) {
  return (
    <div className="flex flex-col gap-6">
      <Card className="p-5 sm:p-6">
        <h2 className="text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
          Method pipeline
        </h2>
        <ol className="mt-5 flex flex-col gap-0 lg:flex-row lg:items-stretch">
          {PIPELINE.map((item, i) => (
            <li key={item.step} className="flex lg:flex-1">
              <div className="flex-1 rounded border border-border bg-surface-2 p-4">
                <p className="tabular text-xs text-faint">
                  {String(i + 1).padStart(2, "0")}
                </p>
                <h3 className="mt-1 text-sm font-medium text-text">
                  {item.step}
                </h3>
                <p className="mt-2 text-xs leading-relaxed text-muted">
                  {item.detail}
                </p>
              </div>
              {i < PIPELINE.length - 1 ? (
                <span
                  aria-hidden
                  className="hidden items-center px-1 text-faint lg:flex"
                >
                  <ArrowRight size={14} strokeWidth={1.5} />
                </span>
              ) : null}
            </li>
          ))}
        </ol>
        <div className="mt-5 flex flex-wrap gap-2">
          <StatusChip tone="success">
            Deployed: {manifest.deployed_model}
          </StatusChip>
          <StatusChip tone="neutral">
            {formatInt(manifest.dataset.n_clean)} clean rows
          </StatusChip>
          <StatusChip tone="neutral">
            seed {manifest.environment.seed}
          </StatusChip>
          <StatusChip tone="neutral">
            scikit-learn {manifest.environment.scikit_learn}
          </StatusChip>
          <StatusChip tone="neutral">
            artifacts generated {manifest.generated_at.slice(0, 10)}
          </StatusChip>
        </div>
        <p className="mt-4 max-w-3xl text-sm leading-relaxed text-muted">
          Selection rule, as recorded in the manifest: {manifest.selection_rule}
        </p>
      </Card>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card className="p-5 sm:p-6">
          <h2 className="text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
            Limitations
          </h2>
          <ul className="mt-4 flex flex-col gap-3 text-sm leading-relaxed text-muted">
            {LIMITATIONS.map((item) => (
              <li key={item} className="flex gap-3">
                <span
                  aria-hidden
                  className="mt-2 h-1 w-1 shrink-0 rounded-full bg-faint"
                />
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </Card>

        <div className="flex flex-col gap-6">
          <Card className="p-5 sm:p-6">
            <h2 className="text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
              Dataset citation
            </h2>
            <ul className="mt-4 flex flex-col gap-3 text-sm leading-relaxed text-muted">
              <li>
                Ekaputra (2026),{" "}
                <span className="font-mono text-[13px] text-text">
                  0xRafie/indonesian-gambling-multimodal-dataset
                </span>{" "}
                on Hugging Face. License as found: dataset-card metadata
                cc-by-nc-4.0, README text CC BY 4.0 — both cited, academic use,
                attribution required.
              </li>
              <li>
                Uploaded JudolGuardData template dataset: synthetic
                template-generated Indonesian texts across seven obfuscation
                techniques, combined with the captions above (
                {formatInt(manifest.dataset.n_raw)} raw rows,{" "}
                {formatInt(manifest.dataset.n_clean)} after cleaning).
              </li>
            </ul>
          </Card>

          <Card className="p-5 sm:p-6">
            <h2 className="text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
              Team
            </h2>
            <ul className="mt-4 grid gap-3 sm:grid-cols-2">
              {[
                "Team member 1",
                "Team member 2",
                "Team member 3",
                "Team member 4",
              ].map((name) => (
                <li
                  key={name}
                  className="rounded border border-dashed border-border-strong p-4"
                >
                  <p className="text-sm font-medium text-text">{name}</p>
                  <p className="mt-1 text-xs text-faint">
                    Name and role to be filled in by the team.
                  </p>
                </li>
              ))}
            </ul>
            <p className="mt-4 text-xs text-faint">
              Data Mining course project. Placeholders are explicit — no names
              are invented here.
            </p>
          </Card>
        </div>
      </div>
    </div>
  );
}

export function About() {
  const manifest = useArtifact("manifest");
  return (
    <PageShell>
      <PageHeader
        eyebrow="About"
        title="Built to be checked, not trusted blindly."
        description="Method pipeline, limitations, dataset citations, and the team. The model was trained on Facebook/TikTok/X captions plus template-generated obfuscated texts; it is not validated for WhatsApp/SMS or unseen real-world wording, and its output is not legal evidence."
      />
      <ArtifactGate state={manifest} artifactLabel="manifest.json">
        {(data: Manifest) => <AboutBody manifest={data} />}
      </ArtifactGate>
    </PageShell>
  );
}
