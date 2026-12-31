/**
 * Artifact contract schemas (EX-01) — TECHSTACK §6.
 * Mirrors the Python validator in ml/pipeline/export.py. Every artifact
 * carries schema_version: 1 and is validated at load; a mismatch must
 * disable prediction rather than fall back to any heuristic (RULES §1).
 */
import { z } from "zod";

export const preprocessingSchema = z.looseObject({
  profile: z.string(),
  steps: z.array(z.string()).min(1),
  url_token: z.string(),
  mention_token: z.string(),
  homoglyph_map: z.record(z.string(), z.string()),
  leet_map: z.record(z.string(), z.string()),
  normalization_map: z.record(z.string(), z.string()),
  stopwords: z.array(z.string()),
  stem_map: z.record(z.string(), z.string()).nullable(),
});

export const charBlockSchema = z.looseObject({
  analyzer: z.literal("char_wb"),
  ngram_range: z.tuple([z.number(), z.number()]),
  sublinear_tf: z.boolean(),
  weight: z.number(),
  terms: z.array(z.string()).min(1),
  idf: z.array(z.number()),
});

export const vectorizerSchema = z.looseObject({
  token_pattern: z.string(),
  ngram_range: z.tuple([z.number(), z.number()]),
  sublinear_tf: z.boolean(),
  use_idf: z.boolean(),
  smooth_idf: z.boolean(),
  norm: z.string(),
  terms: z.array(z.string()).min(1),
  idf: z.array(z.number()),
  // Model v2: optional char_wb TF-IDF block concatenated after word terms.
  char_block: charBlockSchema.nullable().optional(),
});

export const calibrationSchema = z.looseObject({
  method: z.literal("platt_sigmoid"),
  a: z.number(),
  b: z.number(),
  trained_on: z.string(),
});

const linearClassifierSchema = z.looseObject({
  type: z.literal("linear"),
  classes: z.tuple([z.literal(0), z.literal(1)]),
  coef: z.array(z.number()),
  intercept: z.number(),
  decision_threshold: z.number(),
});

const nbClassifierSchema = z.looseObject({
  type: z.literal("multinomial_nb"),
  classes: z.tuple([z.literal(0), z.literal(1)]),
  class_log_prior: z.tuple([z.number(), z.number()]),
  feature_log_prob: z.tuple([z.array(z.number()), z.array(z.number())]),
  decision_threshold: z.number(),
});

export const modelSchema = z
  .looseObject({
    schema_version: z.literal(1),
    model_name: z.string(),
    model_version: z.string().optional(),
    trained_at: z.string(),
    preprocessing: preprocessingSchema,
    vectorizer: vectorizerSchema,
    classifier: z.discriminatedUnion("type", [
      linearClassifierSchema,
      nbClassifierSchema,
    ]),
    calibration: calibrationSchema.nullable(),
  })
  .refine(
    (m) => m.vectorizer.terms.length === m.vectorizer.idf.length,
    "terms/idf misaligned",
  )
  .refine(
    (m) =>
      m.classifier.type !== "linear" ||
      m.classifier.coef.length ===
        m.vectorizer.terms.length +
          (m.vectorizer.char_block?.terms.length ?? 0),
    "coef misaligned with terms",
  )
  .refine(
    (m) =>
      m.classifier.type !== "multinomial_nb" ||
      m.classifier.feature_log_prob.every(
        (row) => row.length === m.vectorizer.terms.length,
      ),
    "feature_log_prob misaligned with terms",
  );

export const manifestSchema = z.looseObject({
  schema_version: z.literal(1),
  generated_at: z.string(),
  dataset: z.looseObject({
    sources: z.array(z.string()),
    n_raw: z.number(),
    n_clean: z.number(),
    label_counts_clean: z.record(z.string(), z.number()).optional(),
    license_note: z.string(),
  }),
  deployed_model: z.string(),
  deployed_params: z.record(z.string(), z.unknown()).optional(),
  preprocessing_profile: z.string().optional(),
  tfidf: z
    .looseObject({
      config: z.string(),
      vocab_size: z.number().optional(),
    })
    .optional(),
  selection_rule: z.string(),
  environment: z.looseObject({
    python: z.string(),
    scikit_learn: z.string(),
    xgboost: z.string(),
    seed: z.number(),
  }),
  files: z.record(
    z.string(),
    z.looseObject({ sha256: z.string(), bytes: z.number() }),
  ),
});

const confusionSchema = z.looseObject({
  tn: z.number(),
  fp: z.number(),
  fn: z.number(),
  tp: z.number(),
});

export const metricsSchema = z.looseObject({
  schema_version: z.literal(1),
  test_size: z.number(),
  selected_model: z.string(),
  deployed: z
    .looseObject({
      model_version: z.string(),
      evaluation: z.looseObject({
        test_original: z.looseObject({ macro_f1: z.number() }),
      }),
    })
    .optional(),
  v2: z
    .looseObject({
      v2: z.looseObject({
        test_original: z.looseObject({ macro_f1: z.number() }),
      }),
    })
    .optional(),
  v4: z
    .looseObject({
      v4: z.looseObject({
        test_original: z.looseObject({ macro_f1: z.number() }),
      }),
    })
    .optional(),
  models: z
    .array(
      z.looseObject({
        model_name: z.string(),
        params: z.record(z.string(), z.unknown()),
        preprocessing_profile: z.string(),
        cv: z.looseObject({
          macro_f1_mean: z.number(),
          macro_f1_std: z.number(),
          recall_mean: z.number().optional(),
        }),
        tfidf: z
          .looseObject({
            config: z.string(),
            ngram_range: z.tuple([z.number(), z.number()]).optional(),
          })
          .optional(),
        per_source_test: z
          .record(
            z.string(),
            z.looseObject({
              macro_f1: z.number(),
              n: z.number(),
            }),
          )
          .optional(),
        test: z.looseObject({
          accuracy: z.number(),
          precision: z.number(),
          recall: z.number(),
          f1: z.number(),
          macro_f1: z.number(),
          pr_auc: z.number().nullable(),
        }),
        macro_f1_ci95: z.tuple([z.number(), z.number()]),
        confusion_matrix: confusionSchema,
        train_seconds: z.number(),
        predict_ms_per_text: z.number(),
      }),
    )
    .length(6),
});

export const experimentsSchema = z.looseObject({
  schema_version: z.literal(1),
  experiments: z.array(
    z.looseObject({
      id: z.string(),
      title: z.string(),
      question: z.string(),
      answers_rq: z.array(z.string()).optional(),
      protocol: z.record(z.string(), z.unknown()),
      rows: z.array(z.record(z.string(), z.unknown())),
      selection: z.unknown().optional(),
    }),
  ),
});

const labelCounts = z.record(z.string(), z.number());

export const datasetStatsSchema = z.looseObject({
  schema_version: z.literal(1),
  n_raw: z.number(),
  n_clean: z.number(),
  label_counts: labelCounts,
  source_x_label: z.record(z.string(), labelCounts),
  platform_x_label_hf_only: z.record(z.string(), labelCounts),
  teknik_x_label_upload_only: z.record(z.string(), labelCounts),
  templates_upload_only: z
    .looseObject({
      count: z.number(),
      rows_per_template_min: z.number(),
      rows_per_template_max: z.number(),
    })
    .optional(),
  text_len_chars_by_source_label_median: z
    .record(z.string(), z.number())
    .optional(),
  mean_tokens_per_text_by_source: z.record(z.string(), z.number()).optional(),
  dataset: z
    .looseObject({
      sources: z.array(z.string()),
      license_note: z.string(),
      attribution: z.string(),
      disclaimer: z.string(),
    })
    .optional(),
  quality_audit: z
    .looseObject({
      clean_log: z.looseObject({
        raw_rows: z.number(),
        clean_rows: z.number(),
        removed_by_reason: z.record(z.string(), z.number()),
      }),
      hf: z.looseObject({
        rows: z.number(),
        empty_text: z.number(),
        exact_unique_text: z.number(),
        normalized_unique_text: z.number(),
        normalized_duplicate_extra_rows: z.number(),
        normalized_conflicting_label_groups: z.number(),
      }),
      upload: z.looseObject({
        rows: z.number(),
        empty_text: z.number(),
        exact_unique_text: z.number(),
        normalized_unique_text: z.number(),
        normalized_duplicate_extra_rows: z.number(),
        normalized_conflicting_label_groups: z.number(),
      }),
    })
    .optional(),
  text_len_chars_histogram: z
    .looseObject({
      bins: z.array(z.string()),
      by_source: z.record(z.string(), z.record(z.string(), z.number())),
      by_label: z
        .record(z.string(), z.record(z.string(), z.number()))
        .optional(),
    })
    .optional(),
  top_terms_by_label: z
    .looseObject({
      note: z.string(),
      by_label: z.record(
        z.string(),
        z.array(z.looseObject({ term: z.string(), count: z.number() })),
      ),
    })
    .optional(),
  // CF-05 extension: masked display samples, capped at 50 (RULES §5.6).
  sample_rows: z
    .array(
      z.looseObject({
        source: z.string(),
        label: z.union([z.literal(0), z.literal(1)]),
        platform: z.string().nullable(),
        teknik: z.string().nullable(),
        text_masked_truncated: z.string(),
      }),
    )
    .max(50)
    .optional(),
  sample_rows_note: z.string().optional(),
});

export const goldenTestsSchema = z.looseObject({
  schema_version: z.literal(1),
  model_name: z.string(),
  n_total: z.number(),
  entries: z
    .array(
      z.looseObject({
        id: z.string(),
        origin: z.enum(["held_out_test", "edge_case"]),
        source: z.string().nullable(),
        platform: z.string().nullable(),
        teknik: z.string().nullable(),
        true_label: z.union([z.literal(0), z.literal(1)]).nullable(),
        text: z.string(),
        expected_cleaned: z.string(),
        expected_tokens: z.array(z.string()),
        expected_score: z.number(),
        expected_probability: z.number().optional(),
        expected_label: z.union([z.literal(0), z.literal(1)]),
        nb_expected_score: z.number(),
        nb_expected_label: z.union([z.literal(0), z.literal(1)]),
      }),
    )
    .min(300),
});

export const errorAnalysisSchema = z.looseObject({
  schema_version: z.literal(1),
  model_name: z.string(),
  note: z.string().optional(),
  false_positive_total: z.number().optional(),
  false_negative_total: z.number().optional(),
  fp_by_platform_hf: z.record(z.string(), z.number()).optional(),
  fn_by_platform_hf: z.record(z.string(), z.number()).optional(),
  top_errors: z.array(
    z.looseObject({
      kind: z.string(),
      score: z.number(),
      source: z.string(),
      platform: z.string().nullable().optional(),
      teknik: z.string().nullable().optional(),
      true_label: z.number(),
      predicted_label: z.number(),
      text_masked_truncated: z.string(),
    }),
  ),
});

export const artifactSchemas = {
  "manifest.json": manifestSchema,
  "model.json": modelSchema,
  "nb_model.json": modelSchema,
  "metrics.json": metricsSchema,
  "experiments.json": experimentsSchema,
  "dataset_stats.json": datasetStatsSchema,
  "golden_tests.json": goldenTestsSchema,
  "error_analysis.json": errorAnalysisSchema,
} as const;

export type ArtifactName = keyof typeof artifactSchemas;
export type ModelArtifact = z.infer<typeof modelSchema>;
export type PreprocessingConfig = z.infer<typeof preprocessingSchema>;
export type Manifest = z.infer<typeof manifestSchema>;
export type GoldenTests = z.infer<typeof goldenTestsSchema>;
export type Metrics = z.infer<typeof metricsSchema>;
export type Experiments = z.infer<typeof experimentsSchema>;
export type DatasetStats = z.infer<typeof datasetStatsSchema>;
export type ErrorAnalysis = z.infer<typeof errorAnalysisSchema>;

export function parseArtifact<K extends ArtifactName>(
  name: K,
  data: unknown,
): z.infer<(typeof artifactSchemas)[K]> {
  return artifactSchemas[name].parse(data) as z.infer<
    (typeof artifactSchemas)[K]
  >;
}
