import { useMemo, useState } from "react";
import { useArtifact } from "../lib/artifacts/useArtifact";
import type { ModelArtifact } from "../lib/artifacts/schema";
import { preprocess } from "../lib/nlp/preprocess";
import { termIndex, tfidfWeights } from "../lib/nlp/tfidf";
import { ngrams, tokenize } from "../lib/nlp/tokenize";
import { preprocessTrace } from "../lib/nlp/trace";
import { formatInt } from "../lib/utils";
import { Card } from "../components/ui/card";
import { ArtifactGate } from "../components/system/ArtifactGate";
import { StatusChip } from "../components/system";
import { PageHeader, PageShell } from "../components/layout/PageHeader";
import { EXAMPLES } from "../components/detector/shared";

function Lab({ model }: { model: ModelArtifact }) {
  const [text, setText] = useState(EXAMPLES[1].text);
  const cfg = model.preprocessing;
  const trace = useMemo(() => preprocessTrace(text, cfg), [text, cfg]);
  const cleaned = useMemo(() => preprocess(text, cfg), [text, cfg]);
  const tokens = useMemo(() => tokenize(cleaned), [cleaned]);
  const vocab = useMemo(() => termIndex(model), [model]);
  const charBlock = model.vectorizer.char_block;
  const charMatches = useMemo(() => {
    if (!charBlock) return 0;
    const features = tfidfWeights(model, tokens, cleaned);
    return [...features.keys()].filter((idx) => idx >= vocab.size).length;
  }, [charBlock, model, tokens, cleaned, vocab]);
  const grams = useMemo(
    () => ngrams(tokens, model.vectorizer.ngram_range),
    [tokens, model],
  );
  const inVocab = grams.filter((g) => vocab.has(g)).length;

  return (
    <div className="grid gap-6 lg:grid-cols-[1fr_1.2fr]">
      <div className="flex flex-col gap-6">
        <Card className="p-5 sm:p-6">
          <label
            htmlFor="lab-text"
            className="text-[11px] font-medium uppercase tracking-[0.08em] text-faint"
          >
            Input text
          </label>
          <textarea
            id="lab-text"
            value={text}
            onChange={(e) => setText(e.target.value)}
            rows={6}
            className="mt-2 w-full resize-y rounded border border-border bg-bg p-4 text-base text-text placeholder:text-faint"
            placeholder="Type or paste a text to normalize…"
          />
          <div className="mt-3 flex flex-wrap gap-2">
            {EXAMPLES.map((ex) => (
              <button
                key={ex.label}
                type="button"
                onClick={() => setText(ex.text)}
                className="min-h-[44px] rounded-sm border border-border-strong px-3 text-xs text-muted transition-colors duration-150 hover:bg-surface-2 hover:text-text"
              >
                {ex.label}
              </button>
            ))}
          </div>
          <h2 className="mt-6 text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
            Cleaned output (identical to the Detector)
          </h2>
          <p className="mt-2 break-words rounded border border-border bg-surface-2 px-3 py-2 font-mono text-[13px] text-text">
            {cleaned || "(empty after preprocessing)"}
          </p>
        </Card>

        <Card className="p-5 sm:p-6">
          <h2 className="text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
            Active TF-IDF configuration
          </h2>
          <dl className="tabular mt-3 grid grid-cols-2 gap-x-6 gap-y-2 text-sm">
            {[
              ["Profile", cfg.profile],
              [
                "Word n-gram range",
                `${model.vectorizer.ngram_range[0]}–${model.vectorizer.ngram_range[1]} (unigram + bigram)`,
              ],
              [
                "Sublinear TF",
                model.vectorizer.sublinear_tf ? "yes (1 + ln tf)" : "no",
              ],
              ["IDF", model.vectorizer.use_idf ? "yes, smooth" : "no"],
              ["Norm", model.vectorizer.norm.toUpperCase()],
              [
                "Word vocabulary",
                `${formatInt(model.vectorizer.terms.length)} terms`,
              ],
              ...(charBlock
                ? [
                    ["Character n-gram range", charBlock.ngram_range.join("–")],
                    ["Character vocabulary", `${formatInt(charBlock.terms.length)} terms`],
                  ]
                : []),
              ["Token pattern", model.vectorizer.token_pattern],
              ["Stopwords", `${cfg.stopwords.length} (negations kept)`],
            ].map(([k, v]) => (
              <div key={k} className="contents">
                <dt className="text-muted">{k}</dt>
                <dd className="break-all font-mono text-[13px] text-text">
                  {v}
                </dd>
              </div>
            ))}
          </dl>
          <p className="mt-3 text-xs text-faint">
            Configuration read from model.json; the same block drives the
            Detector, so both pages always agree.
          </p>
        </Card>
      </div>

      <div className="flex flex-col gap-6">
        <Card className="p-5 sm:p-6">
          <h2 className="text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
            Step by step — before / after
          </h2>
          <ol className="mt-4 flex flex-col">
            {trace.map((step, i) => (
              <li
                key={step.step}
                className="relative border-l border-border pb-5 pl-6 last:pb-0"
              >
                <span
                  aria-hidden
                  className={`absolute -left-[5px] top-1 h-2.5 w-2.5 rounded-full border ${
                    step.changed
                      ? "border-primary bg-primary"
                      : "border-border-strong bg-surface"
                  }`}
                />
                <p className="text-sm text-text">
                  <span className="tabular text-faint">{i + 1}.</span>{" "}
                  {step.label}{" "}
                  <span className="font-mono text-xs text-faint">
                    {step.step}
                  </span>
                  {!step.changed ? (
                    <StatusChip tone="neutral" className="ml-2">
                      unchanged
                    </StatusChip>
                  ) : null}
                </p>
                <p className="mt-1 break-words font-mono text-xs text-faint line-through decoration-border-strong">
                  {step.before || "(empty)"}
                </p>
                <p className="mt-1 break-words rounded border border-border bg-surface-2 px-3 py-2 font-mono text-[13px] text-text">
                  {step.after || "(empty)"}
                </p>
              </li>
            ))}
          </ol>
        </Card>

        <Card className="p-5 sm:p-6">
          <h2 className="text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
            Word n-grams vs vocabulary
          </h2>
          <p className="tabular mt-2 text-sm text-muted">
            {tokens.length} tokens · {grams.length} n-grams · {inVocab} in
            vocabulary · {grams.length - inVocab} out-of-vocabulary (ignored by
            the model)
          </p>
          {grams.length === 0 ? (
            <p className="mt-3 text-sm text-muted">
              No word tokens of two or more characters.
            </p>
          ) : (
            <ul className="mt-3 flex flex-wrap gap-2" aria-label="N-grams">
              {grams.map((gram, i) => {
                const known = vocab.has(gram);
                return (
                  <li
                    key={`${gram}-${i}`}
                    title={known ? "In vocabulary" : "Out of vocabulary"}
                    className={`rounded-sm border px-2 py-1 font-mono text-xs ${
                      known
                        ? "border-success/50 bg-success-bg text-success"
                        : "border-border bg-surface-2 text-faint"
                    }`}
                  >
                    {gram}
                    <span className="sr-only">
                      {known ? " (in vocabulary)" : " (out of vocabulary)"}
                    </span>
                  </li>
                );
              })}
            </ul>
          )}
          {charBlock ? (
            <p className="mt-3 text-sm text-muted">
              {formatInt(charMatches)} distinct character n-grams matched the vocabulary.
            </p>
          ) : null}
          <ul className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-xs text-muted">
            <li className="flex items-center gap-2">
              <span
                aria-hidden
                className="h-3 w-3 rounded-sm bg-success-bg ring-1 ring-success/50"
              />
              In vocabulary
            </li>
            <li className="flex items-center gap-2">
              <span
                aria-hidden
                className="h-3 w-3 rounded-sm bg-surface-2 ring-1 ring-border"
              />
              Out-of-vocabulary
            </li>
          </ul>
        </Card>
      </div>
    </div>
  );
}

export function Preprocessing() {
  const model = useArtifact("model");
  return (
    <PageShell>
      <PageHeader
        eyebrow="Preprocessing lab"
        title="See every normalization step"
        description="P-full preprocessing unfolds obfuscated spellings before TF-IDF: unicode normalization, homoglyph and leet mapping, separator joining, and stopword removal with negations kept. The output here is byte-identical to what the Detector feeds the model."
      />
      <ArtifactGate state={model} artifactLabel="model.json">
        {(data: ModelArtifact) => <Lab model={data} />}
      </ArtifactGate>
    </PageShell>
  );
}
