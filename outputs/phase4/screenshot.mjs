import { chromium } from "playwright-core";
const exe = process.env.HOME + "/.cache/ms-playwright/chromium_headless_shell-1259/chrome-headless-shell-linux64/chrome-headless-shell";
const browser = await chromium.launch({ executablePath: exe });
const base = "http://127.0.0.1:5173";
const shots = [
  { name: "home-desktop-1280", path: "/", width: 1280, height: 900 },
  { name: "home-mobile-360", path: "/", width: 360, height: 800 },
  { name: "home-mobile-390", path: "/", width: 390, height: 844 },
  { name: "dev-components-desktop-1280", path: "/dev/components", width: 1280, height: 1000 },
  { name: "dev-components-mobile-360", path: "/dev/components", width: 360, height: 800 },
];
for (const s of shots) {
  const page = await browser.newPage({ viewport: { width: s.width, height: s.height } });
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  await page.goto(base + s.path, { waitUntil: "networkidle" });
  await page.waitForTimeout(600);
  const overflow = await page.evaluate(() => ({
    scrollWidth: document.documentElement.scrollWidth,
    innerWidth: window.innerWidth,
    title: document.title,
    h1: document.querySelector("h1")?.textContent?.trim(),
  }));
  await page.screenshot({ path: `outputs/phase4/screenshots/${s.name}.png`, fullPage: s.name.includes("dev") ? false : true });
  console.log(s.name, JSON.stringify(overflow), "errors:", errors.slice(0,3));
  await page.close();
}
await browser.close();
