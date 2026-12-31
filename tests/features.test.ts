/**
 * Phase 5 core-feature units (CF-01..CF-04): CSV safety, batch core at
 * the 5,000-row limit, preprocessing trace identity with the Detector,
 * and example-chip verdicts against the real deployed model.
 */
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { parseArtifact } from "../src/lib/artifacts/schema";
import { predictBatchChunk, summarizeBatch } from "../src/lib/batch";
import { escapeCsvCell, parseCsv, toCsv } from "../src/lib/csv";
import { predict } from "../src/lib/nlp/classifier";
import { preprocess } from "../src/lib/nlp/preprocess";
import { preprocessTrace } from "../src/lib/nlp/trace";
import { charWbGrams } from "../src/lib/nlp/tfidf";
import { EXAMPLES } from "../src/components/detector/shared";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const model = parseArtifact(
  "model.json",
  JSON.parse(readFileSync(join(ROOT, "public/artifacts/model.json"), "utf-8")),
);

it("uses Unicode code points and emits short padded tokens once in char_wb", () => {
  expect(charWbGrams("🎰⚡ a", [3, 5])).toEqual([" 🎰⚡", "🎰⚡ ", " 🎰⚡ ", " a "]);
  expect(charWbGrams("a\uFEFFb", [3, 3])).toEqual([" a\uFEFF", "a\uFEFFb", "\uFEFFb "]);
});

describe("CSV parse/export (CF-03, BATCH-5)", () => {
  it("parses quoted cells, CRLF, BOM, and embedded commas/newlines", () => {
    const csv = parseCsv(
      '\uFEFFtext,label\r\n"halo, dunia",0\r\n"baris ""kutip""\nkedua",1\r\nbiasa,0',
    );
    expect(csv.headers).toEqual(["text", "label"]);
    expect(csv.rows).toHaveLength(3);
    expect(csv.rows[0].text).toBe("halo, dunia");
    expect(csv.rows[1].text).toBe('baris "kutip"\nkedua');
  });

  it("escapes formula injection and quotes correctly for Excel", () => {
    expect(escapeCsvCell("=SUM(A1:A2)")).toBe("'=SUM(A1:A2)");
    expect(escapeCsvCell("+cmd")).toBe("'+cmd");
    expect(escapeCsvCell("-2+3")).toBe("'-2+3");
    expect(escapeCsvCell("@mention")).toBe("'@mention");
    expect(escapeCsvCell('a,"b"')).toBe('"a,""b"""');
    expect(escapeCsvCell(0.9864)).toBe("0.9864");
    const out = toCsv(
      ["text", "score"],
      [
        ["=evil", 1.5],
        ["aman", -0.2],
      ],
    );
    expect(out.startsWith("\uFEFF")).toBe(true);
    expect(out).toContain("'=evil,1.5");
    // Round-trip: our own parser reads the export back cleanly.
    const back = parseCsv(out);
    expect(back.rows[0].text).toBe("'=evil");
    expect(back.rows[1].score).toBe("-0.2");
  });
});

describe("batch core (CF-03)", () => {
  it("scores 5,000 rows in chunks without error and summarizes", () => {
    const texts = Array.from({ length: 5000 }, (_, i) =>
      i % 2 === 0 ? EXAMPLES[0].text : EXAMPLES[2].text,
    );
    const started = performance.now();
    const results = [];
    for (let start = 0; start < texts.length; start += 200) {
      results.push(
        ...predictBatchChunk(model, texts.slice(start, start + 200), start),
      );
    }
    const elapsed = performance.now() - started;
    expect(results).toHaveLength(5000);
    const summary = summarizeBatch(results);
    expect(summary.promotion).toBe(2500);
    expect(summary.nonPromotion).toBe(2500);
    // Worker keeps this off the main thread in the app; the core itself
    // must stay fast enough that 5k rows is seconds, not minutes.
    expect(elapsed).toBeLessThan(30_000);
  });
});

describe("preprocessing trace (CF-04)", () => {
  it("final trace output is identical to Detector preprocessing", () => {
    const samples = [
      ...EXAMPLES.map((e) => e.text),
      "𝐌𝐎𝐃𝐀𝐋 kecil di https://contoh.invalid/x @seseorang m.o.d.a.l 100rb!!!",
      "",
      "😀😀😀",
    ];
    for (const text of samples) {
      const trace = preprocessTrace(text, model.preprocessing);
      expect(trace).toHaveLength(model.preprocessing.steps.length);
      expect(trace[trace.length - 1].after).toBe(
        preprocess(text, model.preprocessing),
      );
      expect(trace[trace.length - 1].after).toBe(predict(text, model).cleaned);
      // Each step's before is the previous step's after.
      for (let i = 1; i < trace.length; i++) {
        expect(trace[i].before).toBe(trace[i - 1].after);
      }
    }
  });
});

describe("example chips (CF-01, RULES §5.5)", () => {
  it("hand-written examples give the expected verdicts, brands masked", () => {
    const expected = [1, 1, 0, 0];
    EXAMPLES.forEach((ex, i) => {
      expect(ex.text).not.toMatch(/https?:|www\./i);
      expect(predict(ex.text, model).label, ex.label).toBe(expected[i]);
    });
  });
});
