import { chromium } from "playwright-core";
import { spawn } from "node:child_process";
import { mkdirSync } from "node:fs";

const server = spawn("npx", ["vite", "preview", "--port", "4173", "--strictPort"], {
  cwd: new URL("../..", import.meta.url).pathname,
  stdio: "ignore",
});
await new Promise((r) => setTimeout(r, 2500));
mkdirSync(new URL("./screenshots", import.meta.url), { recursive: true });
const browser = await chromium.launch({
  executablePath:
    "/home/hatch/.cache/ms-playwright/chromium_headless_shell-1259/chrome-headless-shell-linux64/chrome-headless-shell",
});
try {
  for (const [name, width] of [["desktop-1280", 1280], ["mobile-360", 360]]) {
    const page = await browser.newPage({ viewport: { width, height: 1000 } });
    const errors = [];
    page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
    await page.goto("http://localhost:4173/detect", { waitUntil: "networkidle" });
    await page.getByLabel(/Indonesian text to analyze/).fill("solat 5 waktu pahala pasti gacor");
    await page.getByRole("button", { name: /Analyze/ }).click();
    await page.getByText("Non-promotion", { exact: true }).waitFor();
    const pct = await page.getByText(/Probabilitas promosi \(terkalibrasi\)/).textContent();
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    console.log(name, pct?.trim(), "overflow", overflow, "consoleErrors", errors);
    if (overflow > 0) throw new Error(`horizontal overflow ${overflow}`);
    await page.screenshot({
      path: new URL(`./screenshots/detector-v4-${name}.png`, import.meta.url).pathname,
      fullPage: true,
    });
    await page.close();
  }
} finally {
  await browser.close();
  server.kill();
}
