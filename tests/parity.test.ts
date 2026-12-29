/**
 * Python <-> TypeScript parity (EX-01, EX-05, EX-06; RULES §3.4).
 * Targets: 100% label match on golden_tests.json, score diff <= 1e-5,
 * cleaned string and tokens identical. Also validates every artifact
 * against the zod schemas and the manifest SHA-256 hashes, and checks
 * outputs/artifacts == public/artifacts byte for byte.
 */
import { createHash } from "node:crypto";
import { existsSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  artifactSchemas,
  parseArtifact,
  type ArtifactName,
} from "../src/lib/artifacts/schema";
import { predict, predictNb } from "../src/lib/nlp/predict";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const PUBLIC = join(ROOT, "public", "artifacts");
const OUTPUTS = join(ROOT, "outputs", "artifacts");

function readArtifact(name: ArtifactName): unknown {
  return JSON.parse(readFileSync(join(PUBLIC, name), "utf-8"));
}

describe("artifact contract (EX-01, EX-07)", () => {
  it("every artifact validates against its zod schema", () => {
    for (const name of Object.keys(artifactSchemas) as ArtifactName[]) {
      expect(() => parseArtifact(name, readArtifact(name)), name).not.toThrow();
    }
  });

  it("manifest hashes match files; outputs copy is identical", () => {
    const manifest = parseArtifact(
      "manifest.json",
      readArtifact("manifest.json"),
    );
    for (const [name, info] of Object.entries(manifest.files)) {
      const pub = readFileSync(join(PUBLIC, name));
      // outputs/ is a local training by-product and may be absent in a
      // fresh clone / CI checkout; only compare when it exists.
      const outPath = join(OUTPUTS, name);
      if (existsSync(outPath)) {
        expect(pub.equals(readFileSync(outPath)), `${name} outputs vs public`).toBe(true);
      }
      expect(createHash("sha256").update(pub).digest("hex"), name).toBe(
        info.sha256,
      );
      expect(pub.length, name).toBe(info.bytes);
    }
  });
});

describe("golden parity Python <-> TS (EX-06)", () => {
  it("SVM: 100% label match, cleaned/tokens identical, score diff <= 1e-5", () => {
    const model = parseArtifact("model.json", readArtifact("model.json"));
    const nbModel = parseArtifact(
      "nb_model.json",
      readArtifact("nb_model.json"),
    );
    const golden = parseArtifact(
      "golden_tests.json",
      readArtifact("golden_tests.json"),
    );

    let cleanedMatch = 0;
    let tokensMatch = 0;
    let svmLabelMatch = 0;
    let nbLabelMatch = 0;
    let svmMaxDiff = 0;
    let probMaxDiff = 0;
    let nbMaxDiff = 0;
    const failures: string[] = [];

    for (const entry of golden.entries) {
      const pred = predict(entry.text, model);
      const nbPred = predictNb(entry.text, nbModel);
      if (pred.cleaned === entry.expected_cleaned) cleanedMatch++;
      else
        failures.push(
          `${entry.id} cleaned: ${JSON.stringify(pred.cleaned)} != ${JSON.stringify(entry.expected_cleaned)}`,
        );
      if (JSON.stringify(pred.tokens) === JSON.stringify(entry.expected_tokens))
        tokensMatch++;
      else failures.push(`${entry.id} tokens differ`);
      if (pred.label === entry.expected_label) svmLabelMatch++;
      else
        failures.push(
          `${entry.id} svm label ${pred.label} != ${entry.expected_label}`,
        );
      if (nbPred.label === entry.nb_expected_label) nbLabelMatch++;
      svmMaxDiff = Math.max(
        svmMaxDiff,
        Math.abs(pred.score - entry.expected_score),
      );
      if (entry.expected_probability !== undefined) {
        probMaxDiff = Math.max(
          probMaxDiff,
          Math.abs((pred.probability ?? -1) - entry.expected_probability),
        );
      }
      nbMaxDiff = Math.max(
        nbMaxDiff,
        Math.abs(nbPred.score - entry.nb_expected_score),
      );
    }

    const n = golden.entries.length;
    const results = {
      schema_version: 1,
      n,
      cleaned_match: cleanedMatch,
      tokens_match: tokensMatch,
      svm_label_match: svmLabelMatch,
      svm_label_match_pct: (svmLabelMatch / n) * 100,
      svm_max_score_diff: svmMaxDiff,
      svm_max_probability_diff: probMaxDiff,
      nb_label_match: nbLabelMatch,
      nb_max_score_diff: nbMaxDiff,
      failures: failures.slice(0, 20),
    };
    mkdirSync(join(ROOT, "outputs", "v2"), { recursive: true });
    writeFileSync(
      join(ROOT, "outputs", "v2", "parity_results.json"),
      JSON.stringify(results, null, 2) + "\n",
    );
    console.log("parity:", results);

    expect(failures).toEqual([]);
    expect(cleanedMatch).toBe(n);
    expect(tokensMatch).toBe(n);
    expect(svmLabelMatch).toBe(n);
    expect(nbLabelMatch).toBe(n);
    expect(svmMaxDiff).toBeLessThanOrEqual(1e-5);
    expect(probMaxDiff).toBeLessThanOrEqual(1e-5);
    expect(nbMaxDiff).toBeLessThanOrEqual(1e-5);
  });
});
