/**
 * Unit tests for the NLP port (WF-05, WF-06, WF-08). Behavior-level checks
 * on each preprocessing step plus a tiny hand-made model whose scores are
 * computable by hand. Full-corpus fidelity is the parity test's job.
 */
import { describe, expect, it } from "vitest";
import type {
  ModelArtifact,
  PreprocessingConfig,
} from "../src/lib/artifacts/schema";
import { predict, predictNb } from "../src/lib/nlp/classifier";
import { explain, findSpans, topContributions } from "../src/lib/nlp/explain";
import { preprocess } from "../src/lib/nlp/preprocess";
import { tfidfWeights } from "../src/lib/nlp/tfidf";
import { ngrams, tokenize } from "../src/lib/nlp/tokenize";

const CFG: PreprocessingConfig = {
  profile: "P-full",
  steps: [
    "unicode_nfkc",
    "homoglyph_map",
    "strip_html",
    "url_token",
    "mention_token",
    "casefold",
    "separator_join",
    "leet_map",
    "slang_map",
    "stopword_removal",
    "collapse_ws",
  ],
  url_token: "url",
  mention_token: "user",
  homoglyph_map: { а: "a", о: "o" },
  leet_map: { "0": "o", "4": "a", "5": "s" },
  normalization_map: {},
  stopwords: ["yang", "dan", "di", "ini"],
  stem_map: null,
};

describe("preprocess (WF-05)", () => {
  it("casefolds and collapses whitespace", () => {
    expect(preprocess("  Halo   DUNIA ", CFG)).toBe("halo dunia");
  });

  it("replaces URLs and mentions with tokens", () => {
    expect(preprocess("cek https://contoh.invalid/x dan @teman ya", CFG)).toBe(
      "cek url user ya",
    );
  });

  it("strips HTML tags", () => {
    expect(preprocess("<b>promo</b> besar", CFG)).toBe("promo besar");
  });

  it("joins separator-obfuscated and spaced letters", () => {
    expect(preprocess("m.o.d.a.l kecil", CFG)).toBe("modal kecil");
    expect(preprocess("s t r i k e r hebat", CFG)).toBe("striker hebat");
  });

  it("maps leet but preserves amounts", () => {
    expect(preprocess("m0d4l 100rb", CFG)).toBe("modal 100rb");
  });

  it("maps homoglyphs and unicode fonts via NFKC", () => {
    expect(preprocess("slоt", CFG)).toBe("slot");
    expect(preprocess("𝐬𝐥𝐨𝐭", CFG)).toBe("slot");
  });

  it("removes stopwords but keeps negations", () => {
    const out = preprocess("ini bukan judi dan tidak boleh", CFG);
    expect(out).toContain("bukan");
    expect(out).toContain("tidak");
    expect(out.split(" ")).not.toContain("ini");
    expect(out.split(" ")).not.toContain("dan");
  });

  it("emoji-only and empty input clean to empty", () => {
    expect(preprocess("🔥🔥🔥", CFG)).toBe("🔥🔥🔥");
    expect(tokenize(preprocess("🔥🔥🔥", CFG))).toEqual([]);
    expect(preprocess("", CFG)).toBe("");
    expect(preprocess("   ", CFG)).toBe("");
  });

  it("unknown step is an explicit error, not a silent skip", () => {
    expect(() => preprocess("halo", { ...CFG, steps: ["nope"] })).toThrow(
      /unknown preprocessing step/,
    );
  });
});

describe("tokenize + ngrams (WF-05)", () => {
  it("mirrors sklearn (?u)\\b\\w\\w+\\b: min 2 word chars", () => {
    expect(tokenize("a bb ccc d4 e_f g!")).toEqual(["bb", "ccc", "d4", "e_f"]);
  });

  it("builds unigrams then bigrams joined by one space", () => {
    expect(ngrams(["satu", "dua", "tiga"], [1, 2])).toEqual([
      "satu",
      "dua",
      "tiga",
      "satu dua",
      "dua tiga",
    ]);
  });
});

function tinyModel(): ModelArtifact {
  return {
    schema_version: 1,
    model_name: "tiny",
    trained_at: "2026-12-25T00:00:00Z",
    preprocessing: CFG,
    vectorizer: {
      token_pattern: "(?u)\\b\\w\\w+\\b",
      ngram_range: [1, 2],
      sublinear_tf: true,
      use_idf: true,
      smooth_idf: true,
      norm: "l2",
      terms: ["bonus", "sekolah", "bonus besar"],
      idf: [1, 1, 2],
    },
    classifier: {
      type: "linear",
      classes: [0, 1],
      coef: [2, -1, 3],
      intercept: -0.5,
      decision_threshold: 0,
    },
    calibration: null,
  };
}

describe("tfidf + classifier (WF-06)", () => {
  it("L2-normalizes sublinear TF x IDF", () => {
    const w = tfidfWeights(tinyModel(), ["bonus", "bonus", "sekolah"]);
    // bonus tf=2 -> 1+ln2; sekolah tf=1 -> 1; bigram "bonus sekolah" OOV,
    // "bonus bonus" OOV. Norm = sqrt((1+ln2)^2 + 1).
    const norm = Math.hypot(1 + Math.log(2), 1);
    expect(w.get(0)).toBeCloseTo((1 + Math.log(2)) / norm, 12);
    expect(w.get(1)).toBeCloseTo(1 / norm, 12);
    expect(Math.hypot(...w.values())).toBeCloseTo(1, 12);
  });

  it("predicts promotion side for positive terms", () => {
    const p = predict("bonus besar", tinyModel());
    expect(p.label).toBe(1);
    expect(p.score).toBeGreaterThan(0);
    expect(p.contributions[0].term).toBe("bonus besar");
  });

  it("all-OOV text scores exactly the intercept", () => {
    const p = predict("zzz qqq", tinyModel());
    expect(p.score).toBe(-0.5);
    expect(p.label).toBe(0);
    expect(p.contributions).toEqual([]);
  });

  it("rejects the wrong classifier type explicitly", () => {
    expect(() => predictNb("bonus", tinyModel())).toThrow(/multinomial_nb/);
  });

  it("NB log-odds uses prior difference as bias", () => {
    const model = tinyModel();
    model.classifier = {
      type: "multinomial_nb",
      classes: [0, 1],
      class_log_prior: [-0.6, -0.9],
      feature_log_prob: [
        [-3, -1, -4],
        [-1, -3, -2],
      ],
      decision_threshold: 0,
    };
    const p = predictNb("bonus", model);
    expect(p.bias).toBeCloseTo(-0.3, 12);
    // single in-vocab term, tfidf weight normalizes to 1
    expect(p.score).toBeCloseTo(-0.3 + (-1 - -3), 12);
    expect(p.label).toBe(1);
  });
});

describe("explain (WF-08)", () => {
  it("contributions + bias reconstruct the score exactly", () => {
    const p = predict("bonus besar sekolah bonus", tinyModel());
    const sum = p.contributions.reduce((s, c) => s + c.value, 0) + p.bias;
    expect(sum).toBeCloseTo(p.score, 12);
  });

  it("top-k is signed and ordered by absolute value", () => {
    const top = topContributions(
      [
        { term: "a", value: 0.1, kind: "word" as const },
        { term: "b", value: -2, kind: "word" as const },
        { term: "c", value: 1, kind: "word" as const },
      ],
      2,
    );
    expect(top.map((c) => c.term)).toEqual(["b", "c"]);
  });

  it("maps n-grams to spans on token boundaries only", () => {
    const cleaned = "bonus besar bonusnya bonus";
    const spans = findSpans(cleaned, "bonus", 1);
    expect(spans.map((s) => [s.start, s.end])).toEqual([
      [0, 5],
      [21, 26],
    ]);
    const bigram = findSpans(cleaned, "bonus besar", 2);
    expect(bigram).toEqual([
      { term: "bonus besar", value: 2, start: 0, end: 11 },
    ]);
  });

  it("explain returns legend with both directions", () => {
    const p = predict("bonus besar", tinyModel());
    const ex = explain(p, 2);
    expect(ex.legend.map((l) => l.direction)).toEqual([
      "promotion",
      "non-promotion",
    ]);
    expect(ex.spans.length).toBeGreaterThan(0);
    for (const span of ex.spans) {
      expect(p.cleaned.slice(span.start, span.end)).toBe(span.term);
    }
  });
});
