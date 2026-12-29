import { chromium } from "playwright-core";
const exe = process.env.HOME + "/.cache/ms-playwright/chromium_headless_shell-1259/chrome-headless-shell-linux64/chrome-headless-shell";
const browser = await chromium.launch({ executablePath: exe });
const page = await browser.newPage({ viewport: { width: 1280, height: 1000 } });
await page.goto("http://127.0.0.1:5173/dev/components", { waitUntil: "networkidle" });
await page.waitForTimeout(800);
await page.screenshot({ path: "outputs/phase4/screenshots/dev-components-fullpage-1280.png", fullPage: true });
const charts = await page.evaluate(() => document.querySelectorAll(".recharts-wrapper").length);
console.log("recharts wrappers:", charts);
for (const p of ["/detect","/preprocessing","/dataset","/experiments","/models","/about","/nope"]) {
  await page.goto("http://127.0.0.1:5173" + p, { waitUntil: "networkidle" });
  console.log(p, await page.evaluate(() => document.querySelector("h1")?.textContent?.trim()));
}
const m = await browser.newPage({ viewport: { width: 360, height: 800 } });
await m.goto("http://127.0.0.1:5173/", { waitUntil: "networkidle" });
await m.getByLabel("Open menu").click();
await m.waitForTimeout(300);
await m.screenshot({ path: "outputs/phase4/screenshots/mobile-menu-360.png" });
console.log("menu links:", await m.evaluate(() => [...document.querySelectorAll('nav[aria-label="Mobile"] a')].map(a=>a.textContent.trim()).join(",")));
await browser.close();
