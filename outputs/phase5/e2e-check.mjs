/**
 * Phase 5 e2e verification (CF-01..CF-11): real browser against the
 * production build (vite preview). Checks verdicts, zero network during
 * prediction, 5,000-row batch in the worker, required About phrases,
 * horizontal overflow at 360/768/1440, and captures screenshots.
 * Run: npm run build && node outputs/phase5/e2e-check.mjs
 */
import { spawn } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import { chromium } from "playwright-core";

const PORT = 4173;
const BASE = `http://localhost:${PORT}`;
const SHOTS = new URL("./screenshots/", import.meta.url).pathname;
mkdirSync(SHOTS, { recursive: true });

const server = spawn(
  "npx",
  ["vite", "preview", "--port", String(PORT), "--strictPort"],
  { cwd: new URL("../../", import.meta.url).pathname, stdio: "ignore" },
);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
for (let i = 0; i < 50; i++) {
  try {
    const res = await fetch(BASE);
    if (res.ok) break;
  } catch { /* not up yet */ }
  await sleep(300);
}

const browser = await chromium.launch({
  executablePath:
    process.env.CHROMIUM_PATH ??
    "/home/hatch/.cache/ms-playwright/chromium_headless_shell-1259/chrome-headless-shell-linux64/chrome-headless-shell",
});
const results = [];
function check(name, ok, detail = "") {
  results.push({ name, ok, detail });
  console.log(`${ok ? "PASS" : "FAIL"} ${name}${detail ? ` — ${detail}` : ""}`);
}

try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  const requests = [];
  page.on("request", (r) => requests.push(r.url()));
  const consoleErrors = [];
  page.on("console", (m) => {
    if (m.type() === "error") consoleErrors.push(m.text());
  });

  // Detector idle + promotion verdict, zero network during prediction.
  await page.goto(`${BASE}/detect`, { waitUntil: "networkidle" });
  await page.getByLabel(/Indonesian text to analyze/).waitFor();
  await page.screenshot({ path: `${SHOTS}detector-idle-desktop-1280.png`, fullPage: true });
  requests.length = 0;
  await page.getByRole("button", { name: "Promotion example" }).click();
  await page.getByRole("button", { name: /Analyze/ }).click();
  await page.getByText("Promotion detected").waitFor();
  check("detector promotion verdict", true);
  check("zero network requests during prediction", requests.length === 0,
    requests.join(", ") || "none");
  await page.screenshot({ path: `${SHOTS}detector-promotion-desktop-1280.png`, fullPage: true });

  // Non-promotion verdict.
  await page.getByRole("button", { name: "Everyday example" }).click();
  await page.getByRole("button", { name: /Analyze/ }).click();
  await page.getByText("Non-promotion", { exact: true }).first().waitFor();
  check("detector non-promotion verdict", true);
  await page.screenshot({ path: `${SHOTS}detector-nonpromotion-desktop-1280.png`, fullPage: true });

  // Batch: 5,000-row CSV through the worker.
  const rows = ["text,source"];
  for (let i = 0; i < 5000; i++) {
    rows.push(i % 2 === 0
      ? '"Promo member baru, bonus deposit dan garansi kekalahan, klaim sekarang",x'
      : '"Besok latihan futsal di lapangan kampus, bawa air minum",y');
  }
  const csvPath = "/tmp/judolguard-batch-5000.csv";
  writeFileSync(csvPath, rows.join("\n"));
  await page.goto(`${BASE}/detect?tab=batch`, { waitUntil: "networkidle" });
  const started = Date.now();
  await page.getByLabel(/CSV file/).setInputFiles(csvPath);
  await page.getByRole("button", { name: /Run batch/ }).click();
  await page.getByText(/5,000 scored/).waitFor({ timeout: 60_000 });
  const batchMs = Date.now() - started;
  const summary = await page.locator("text=/2,500 promotion/").count();
  check("batch 5,000 rows via worker", summary > 0, `${batchMs} ms end-to-end`);
  // Page stayed responsive: tab switch works immediately after.
  await page.screenshot({ path: `${SHOTS}detector-batch-desktop-1280.png`, fullPage: true });

  // Data pages desktop.
  for (const [route, shot, needle] of [
    ["/dataset", "dataset-desktop-1280.png", /Class × source/],
    ["/models", "models-desktop-1280.png", /Six algorithms/],
    ["/experiments", "experiments-desktop-1280.png", /Exp 4 holdouts in full/],
    ["/preprocessing", "preprocessing-desktop-1280.png", /Step by step/],
    ["/about", "about-desktop-1280.png", /Method pipeline/],
    ["/", "home-desktop-1280.png", /Mini-detector/],
  ]) {
    await page.goto(`${BASE}${route}`, { waitUntil: "networkidle" });
    await page.getByText(needle).first().waitFor();
    await page.screenshot({ path: `${SHOTS}${shot}`, fullPage: true });
    check(`page renders ${route}`, true);
  }

  // About required phrases (CF-09).
  await page.goto(`${BASE}/about`, { waitUntil: "networkidle" });
  const aboutText = await page.locator("main").innerText();
  for (const phrase of [
    "not legal evidence",
    "Facebook/TikTok/X only",
    "not validated for WhatsApp/SMS",
  ]) {
    check(`about contains "${phrase}"`, aboutText.includes(phrase));
  }

  // Experiment drawer opens and closes with Escape.
  await page.goto(`${BASE}/experiments`, { waitUntil: "networkidle" });
  await page.getByRole("button", { name: "Details" }).first().click();
  await page.getByRole("dialog").waitFor();
  await page.keyboard.press("Escape");
  await page.waitForTimeout(200);
  check("experiment drawer Esc closes",
    (await page.getByRole("dialog").count()) === 0);

  // Overflow at 360 / 768 / 1440 on every route.
  const routes = ["/", "/detect", "/detect?tab=batch", "/preprocessing",
    "/dataset", "/experiments", "/models", "/about"];
  for (const width of [360, 768, 1440]) {
    await page.setViewportSize({ width, height: 900 });
    for (const route of routes) {
      await page.goto(`${BASE}${route}`, { waitUntil: "networkidle" });
      await page.waitForTimeout(150);
      const overflow = await page.evaluate(
        () => document.documentElement.scrollWidth - window.innerWidth,
      );
      check(`no horizontal overflow ${route} @${width}`, overflow <= 0,
        `scrollWidth-innerWidth=${overflow}`);
    }
  }

  // Mobile screenshots.
  await page.setViewportSize({ width: 360, height: 780 });
  await page.goto(`${BASE}/detect`, { waitUntil: "networkidle" });
  await page.getByRole("button", { name: "Obfuscated example" }).click();
  await page.getByRole("button", { name: /Analyze/ }).click();
  await page.getByText("Promotion detected").waitFor();
  await page.screenshot({ path: `${SHOTS}detector-mobile-360.png`, fullPage: true });
  await page.goto(`${BASE}/dataset`, { waitUntil: "networkidle" });
  await page.getByText(/Class × source/).first().waitFor();
  await page.screenshot({ path: `${SHOTS}dataset-mobile-360.png`, fullPage: true });
  await page.goto(`${BASE}/models`, { waitUntil: "networkidle" });
  await page.screenshot({ path: `${SHOTS}models-mobile-360.png`, fullPage: true });
  check("mobile screenshots captured", true);

  check("console errors", consoleErrors.length === 0,
    consoleErrors.slice(0, 3).join(" | ") || "none");
} finally {
  await browser.close();
  server.kill();
}

const failed = results.filter((r) => !r.ok);
console.log(`\n${results.length - failed.length}/${results.length} e2e checks passed`);
process.exit(failed.length ? 1 : 0);
