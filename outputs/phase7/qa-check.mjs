/**
 * Phase 7 QA measurements (QA-05/06/07 + demo-text verification QA-09).
 * Real Chromium (only browser binary on this machine) against the
 * production build. Run: npm run build && node outputs/phase7/qa-check.mjs
 * Writes outputs/phase7/qa-measurements.json.
 */
import { spawn } from "node:child_process";
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { gzipSync } from "node:zlib";
import { chromium } from "playwright-core";

const PORT = 4174;
const BASE = `http://localhost:${PORT}`;
const ROOT = new URL("../../", import.meta.url).pathname;
const results = { checks: [], measurements: {} };
const check = (name, ok, detail = "") => {
  results.checks.push({ name, ok, detail });
  console.log(`${ok ? "PASS" : "FAIL"} ${name}${detail ? ` — ${detail}` : ""}`);
};
const median = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
const p95 = (a) =>
  [...a].sort((x, y) => x - y)[Math.min(a.length - 1, Math.floor(a.length * 0.95))];

// Artifact gzip sizes, measured from the actual files.
const sizes = {};
for (const f of readdirSync(`${ROOT}public/artifacts`)) {
  const buf = readFileSync(`${ROOT}public/artifacts/${f}`);
  sizes[f] = { bytes: buf.length, gzip_bytes: gzipSync(buf).length };
}
results.measurements.artifact_sizes = sizes;
results.measurements.detector_gzip_bytes =
  sizes["model.json"].gzip_bytes + sizes["metrics.json"].gzip_bytes;
check(
  "detector artifacts (model+metrics) gzip < 5 MB budget",
  results.measurements.detector_gzip_bytes < 5_000_000,
  `${results.measurements.detector_gzip_bytes} bytes`,
);
check(
  "model.json gzip < 3 MB target",
  sizes["model.json"].gzip_bytes < 3_000_000,
  `${sizes["model.json"].gzip_bytes} bytes`,
);

// Contrast spot checks from DESIGN tokens (WCAG relative luminance).
function luminance(hex) {
  const c = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);
  const lin = c.map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
  return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
}
const ratio = (a, b) => {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return Math.round(((hi + 0.05) / (lo + 0.05)) * 100) / 100;
};
const contrast = {
  "text #f5f5f5 on surface #101011": ratio("#f5f5f5", "#101011"),
  "muted #a1a1a6 on surface #101011": ratio("#a1a1a6", "#101011"),
  "faint #83838a on surface #101011": ratio("#83838a", "#101011"),
  "faint #83838a on bg #0b0b0c": ratio("#83838a", "#0b0b0c"),
  "danger #ef4444 on bg #0b0b0c": ratio("#ef4444", "#0b0b0c"),
  "success #22c55e on bg #0b0b0c": ratio("#22c55e", "#0b0b0c"),
  "warning #f59e0b on bg #0b0b0c": ratio("#f59e0b", "#0b0b0c"),
  "primary-fg #0a0a0b on primary #fafafa": ratio("#0a0a0b", "#fafafa"),
};
results.measurements.contrast_ratios = contrast;
check(
  "body/muted/faint text contrast >= 4.5:1 on surface",
  contrast["text #f5f5f5 on surface #101011"] >= 4.5 &&
    contrast["muted #a1a1a6 on surface #101011"] >= 4.5 &&
    contrast["faint #83838a on surface #101011"] >= 4.5,
  JSON.stringify(contrast),
);

const server = spawn("npx", ["vite", "preview", "--port", String(PORT), "--strictPort"], {
  cwd: ROOT,
  stdio: "ignore",
});
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
for (let i = 0; i < 60; i++) {
  try {
    if ((await fetch(BASE)).ok) break;
  } catch { /* not up yet */ }
  await sleep(300);
}

const browser = await chromium.launch({
  executablePath:
    process.env.CHROMIUM_PATH ??
    "/home/hatch/.cache/ms-playwright/chromium_headless_shell-1259/chrome-headless-shell-linux64/chrome-headless-shell",
});
results.measurements.browser = `Chromium headless shell (${browser.version()})`;

try {
  // First load + FCP on the home route (local preview, cold page).
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const t0 = Date.now();
  await page.goto(BASE, { waitUntil: "networkidle" });
  results.measurements.home_load_networkidle_ms = Date.now() - t0;
  results.measurements.fcp_ms = await page.evaluate(() => {
    const e = performance.getEntriesByName("first-contentful-paint")[0];
    return e ? Math.round(e.startTime) : null;
  });
  check(
    "first contentful paint < 2 s budget (local preview)",
    results.measurements.fcp_ms !== null && results.measurements.fcp_ms < 2000,
    `FCP ${results.measurements.fcp_ms} ms, networkidle ${results.measurements.home_load_networkidle_ms} ms`,
  );

  // Overflow across routes and viewports.
  const routes = ["/", "/detect", "/preprocessing", "/dataset", "/experiments", "/models", "/about"];
  const overflow = [];
  for (const width of [360, 768, 1440]) {
    await page.setViewportSize({ width, height: 900 });
    for (const route of routes) {
      await page.goto(`${BASE}${route}`, { waitUntil: "networkidle" });
      const sw = await page.evaluate(() => document.documentElement.scrollWidth);
      if (sw > width) overflow.push(`${route}@${width}: scrollWidth ${sw}`);
    }
  }
  check("no horizontal overflow 360/768/1440 x 7 routes", overflow.length === 0,
    overflow.join("; ") || "none");

  // Keyboard-only detector flow: tab until the textarea, type, Ctrl+Enter.
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.goto(`${BASE}/detect`, { waitUntil: "networkidle" });
  await page.getByLabel(/Indonesian text to analyze/).waitFor();
  const tabTrail = [];
  let reachedTextarea = false;
  for (let i = 0; i < 40; i++) {
    await page.keyboard.press("Tab");
    const info = await page.evaluate(() => {
      const el = document.activeElement;
      const cs = getComputedStyle(el);
      return {
        tag: el.tagName,
        id: el.id || "",
        label: (el.getAttribute("aria-label") || el.textContent || "").trim().slice(0, 40),
        outline: `${cs.outlineStyle} ${cs.outlineWidth}`,
      };
    });
    tabTrail.push(info);
    if (info.id === "detect-text") { reachedTextarea = true; break; }
  }
  results.measurements.keyboard_tab_trail = tabTrail;
  check("keyboard Tab reaches detector textarea", reachedTextarea,
    `${tabTrail.length} tabs`);
  const focusOutline = tabTrail.at(-1)?.outline ?? "";
  check("focused textarea has visible outline", !focusOutline.startsWith("none"),
    focusOutline);
  await page.keyboard.type(
    "Promo member baru di [SITUS]: deposit kecil, bonus new member, garansi kekalahan, klaim sekarang juga!",
  );
  await page.keyboard.press("Control+Enter");
  await page.getByText("Promotion detected").waitFor();
  check("keyboard-only analyze (Ctrl+Enter) shows verdict", true);

  // Gauge screen-reader label.
  const gaugeLabel = await page.evaluate(() => {
    const el = document.querySelector('[role="img"][aria-label*="Model score"]');
    return el?.getAttribute("aria-label") ?? null;
  });
  check("radar gauge has aria-label with model score", Boolean(gaugeLabel),
    gaugeLabel ?? "missing");
  results.measurements.gauge_aria_label = gaugeLabel;

  // Chart accessible text alternative on Models.
  await page.goto(`${BASE}/models`, { waitUntil: "networkidle" });
  const chartLabels = await page.evaluate(() =>
    [...document.querySelectorAll('[role="img"][aria-label]')].map((e) =>
      e.getAttribute("aria-label"),
    ),
  );
  results.measurements.models_chart_aria_labels = chartLabels;
  check("models charts expose aria-labels", chartLabels.length > 0,
    `${chartLabels.length} labelled`);

  // Reduced motion: transitions/animations effectively disabled.
  const rmPage = await browser.newPage({
    viewport: { width: 1280, height: 900 },
    reducedMotion: "reduce",
  });
  await rmPage.goto(`${BASE}/detect`, { waitUntil: "networkidle" });
  const motion = await rmPage.evaluate(() => {
    const el = document.querySelector("button");
    const cs = getComputedStyle(el);
    return { transition: cs.transitionDuration, animation: cs.animationDuration };
  });
  results.measurements.reduced_motion = motion;
  const nearZero = (v) => parseFloat(v) < 0.05;
  check("prefers-reduced-motion disables transitions/animations",
    nearZero(motion.transition) && nearZero(motion.animation),
    JSON.stringify(motion));
  await rmPage.close();

  // Single-prediction latency: click Analyze -> verdict text, 30 runs
  // alternating examples (includes React render, model already loaded).
  await page.goto(`${BASE}/detect`, { waitUntil: "networkidle" });
  const latencies = [];
  for (let i = 0; i < 30; i++) {
    await page.getByRole("button", {
      name: i % 2 ? "Everyday example" : "Promotion example",
    }).click();
    const start = Date.now();
    await page.getByRole("button", { name: /Analyze/ }).click();
    await page
      .getByText(i % 2 ? "Non-promotion" : "Promotion detected", { exact: i % 2 === 1 })
      .first()
      .waitFor();
    latencies.push(Date.now() - start);
  }
  results.measurements.single_prediction_ui_ms = {
    runs: latencies.length,
    median: median(latencies),
    p95: p95(latencies),
    max: Math.max(...latencies),
    note: "click-to-verdict incl. render, model already loaded, headless Chromium local",
  };
  check("single prediction median < 200 ms budget",
    median(latencies) < 200,
    `median ${median(latencies)} ms, p95 ${p95(latencies)} ms`);

  // Demo texts (QA-09): verify real verdict + score through the UI.
  const demoTexts = {
    promotion:
      "Promo member baru di [SITUS]: deposit kecil, bonus new member, garansi kekalahan, klaim sekarang juga!",
    non_promotion:
      "Besok ada kelas data mining jam delapan pagi, jangan lupa bawa laptop dan catatan minggu lalu ya.",
    ambiguous_anti_gambling:
      "Jangan main judi online, bonus dan jackpot itu jebakan, lebih baik uangnya ditabung untuk kebutuhan keluarga.",
    ambiguous_news:
      "Pemerintah memblokir situs judi online yang menawarkan bonus deposit kepada masyarakat.",
  };
  const demo = {};
  for (const [key, text] of Object.entries(demoTexts)) {
    await page.getByLabel(/Indonesian text to analyze/).fill(text);
    await page.getByRole("button", { name: /Analyze/ }).click();
    await page.waitForTimeout(150);
    demo[key] = await page.evaluate(() => {
      const body = document.body.innerText;
      const score = body.match(/Model score ([+-]?\d+\.\d+)/)?.[1] ?? null;
      const verdict = body.includes("PROMOTION DETECTED")
        ? "PROMOTION DETECTED"
        : body.includes("NON-PROMOTION")
          ? "NON-PROMOTION"
          : "unknown";
      return { verdict, score };
    });
    demo[key].text = text;
  }
  results.measurements.demo_texts = demo;
  console.log("demo texts:", JSON.stringify(demo, null, 2));

  // Batch 5,000 rows through the worker.
  const rows = ["text,source"];
  for (let i = 0; i < 5000; i++) {
    rows.push(
      i % 2 === 0
        ? '"Promo member baru, bonus deposit dan garansi kekalahan, klaim sekarang",x'
        : '"Besok latihan futsal di lapangan kampus, bawa air minum",y',
    );
  }
  writeFileSync("/tmp/judolguard-qa-batch-5000.csv", rows.join("\n"));
  await page.goto(`${BASE}/detect?tab=batch`, { waitUntil: "networkidle" });
  await page.locator('input[type="file"]').setInputFiles("/tmp/judolguard-qa-batch-5000.csv");
  const batchStart = Date.now();
  await page.getByRole("button", { name: /Analyze|Process|Run/ }).first().click();
  await page.getByText(/5,?000/).first().waitFor({ timeout: 30000 });
  // Wait until summary counts settle (both classes present).
  await page.waitForFunction(
    () => /promotion/i.test(document.body.innerText) &&
      document.body.innerText.includes("2,500"),
    { timeout: 30000 },
  ).catch(() => {});
  results.measurements.batch_5000_ms = Date.now() - batchStart;
  check("batch 5,000 rows < 30 s budget", results.measurements.batch_5000_ms < 30000,
    `${results.measurements.batch_5000_ms} ms`);
} finally {
  await browser.close();
  server.kill();
}

const failed = results.checks.filter((c) => !c.ok);
writeFileSync(
  `${ROOT}outputs/phase7/qa-measurements.json`,
  JSON.stringify(results, null, 2),
);
console.log(`\n${results.checks.length - failed.length}/${results.checks.length} checks passed`);
process.exit(failed.length ? 1 : 0);
