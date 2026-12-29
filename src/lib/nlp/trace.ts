/**
 * Step-by-step preprocessing trace for the Preprocessing Lab (CF-04) and
 * the Detector trace (DET-7). Implemented by re-running the exact same
 * preprocess() with a growing prefix of the configured steps, so the
 * final trace output is identical to the Detector's cleaned text by
 * construction — parity cannot drift between the two pages.
 */
import type { PreprocessingConfig } from "../artifacts/schema";
import { preprocess } from "./preprocess";

export interface TraceStep {
  step: string;
  label: string;
  before: string;
  after: string;
  changed: boolean;
}

const STEP_LABELS: Record<string, string> = {
  unicode_nfkc: "Unicode NFKC normalization (fancy fonts → plain letters)",
  homoglyph_map: "Homoglyph mapping (look-alike letters → Latin)",
  strip_html: "Strip HTML tags",
  url_token: "Replace URLs with the url token",
  mention_token: "Replace @mentions with the user token",
  casefold: "Casefold to lowercase",
  separator_join: "Join separated letters (m.o.d.a.l → modal)",
  leet_map: "Leet mapping (m0d4l → modal, amounts kept)",
  slang_map: "Slang normalization map",
  stopword_removal: "Stopword removal (negations kept)",
  collapse_ws: "Collapse whitespace",
};

export function stepLabel(step: string): string {
  return STEP_LABELS[step] ?? step;
}

export function preprocessTrace(
  text: string,
  cfg: PreprocessingConfig,
): TraceStep[] {
  const out: TraceStep[] = [];
  let before = text ?? "";
  cfg.steps.forEach((step, i) => {
    const after = preprocess(text, {
      ...cfg,
      steps: cfg.steps.slice(0, i + 1),
    });
    out.push({
      step,
      label: stepLabel(step),
      before,
      after,
      changed: after !== before,
    });
    before = after;
  });
  return out;
}
