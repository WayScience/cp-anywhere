// Real-browser acceptance check for a built single-cell report.
//
// Usage: node check-single-cell-report.mjs REPORT_DIR
// Serves only REPORT_DIR on 127.0.0.1, opens it in Chromium (Playwright, not a
// DOM mock) and drives it with real pointer, wheel and keyboard input. A page
// that merely loads proves little: one script error leaves every control empty,
// so this checks that the data populated and that each control does its job.
// Set CHROME_PATH to use an installed Chrome instead of Playwright's Chromium.
import assert from "node:assert/strict";
import { readFile, stat } from "node:fs/promises";
import { createServer } from "node:http";
import { extname, join, normalize, resolve } from "node:path";
import { chromium } from "playwright";

const root = resolve(process.argv[2] ?? "");
await stat(join(root, "index.html"));
const TYPES = { ".html": "text/html", ".json": "application/json", ".jpg": "image/jpeg", ".png": "image/png", ".parquet": "application/octet-stream" };

const server = createServer(async (request, response) => {
  const path = normalize(decodeURIComponent(new URL(request.url, "http://x").pathname));
  const file = resolve(join(root, path === "/" ? "index.html" : path));
  if (!file.startsWith(root)) { response.writeHead(403).end(); return; }
  try {
    const body = await readFile(file);
    response.writeHead(200, { "content-type": TYPES[extname(file)] ?? "application/octet-stream" }).end(body);
  } catch { response.writeHead(404).end(); }
});
await new Promise((done) => server.listen(0, "127.0.0.1", done));
const url = `http://127.0.0.1:${server.address().port}/index.html`;

const browser = await chromium.launch(process.env.CHROME_PATH ? { executablePath: process.env.CHROME_PATH } : {});
const problems = [];
const watch = (page) => {
  page.on("pageerror", (error) => problems.push(`page error: ${error.message}`));
  page.on("console", (message) => message.type() === "error" && problems.push(`console: ${message.text()}`));
  page.on("requestfailed", (request) => problems.push(`request failed: ${request.url()}`));
  page.on("response", (reply) => reply.status() >= 400 && problems.push(`HTTP ${reply.status()}: ${reply.url()}`));
};
const settle = (page, ms = 700) => page.waitForTimeout(ms);
const point = (page, index) => page.evaluate((i) => window.cpReport.screenPoint(i), index);
const state = (page) => page.evaluate(() => window.cpReport.state);
const visibleCount = (page) => page.evaluate(() => { let n = 0; for (let i = 0; i < window.cpReport.count; i++) if (window.cpReport.visible(i)) n++; return n; });

try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  watch(page);
  await page.goto(url);
  await page.waitForFunction(() => window.cpReport);
  await settle(page, 1000);

  // 1. Everything the populator fills is filled.
  const filled = await page.evaluate(() => ({
    banner: document.getElementById("error-banner").hidden,
    lede: document.getElementById("lede").textContent,
    count: window.cpReport.count,
    channels: document.querySelectorAll("#channel-toggles input").length,
    colorOptions: document.querySelectorAll("#color-select option").length,
    legend: document.querySelectorAll("#legend button").length,
    measured: document.querySelectorAll("#measurements-table tbody tr").length,
    provenance: document.querySelectorAll("#provenance dt").length,
    footerLinks: document.querySelectorAll("#footer a").length,
    note: document.getElementById("projection-note").textContent,
    settingsRow: [...document.querySelectorAll("#provenance dt")].some((e) => e.textContent === "Projection settings"),
    centered: [...document.querySelectorAll("p, h1, h2, h3, td, th, dd, dt")].filter((e) => getComputedStyle(e).textAlign === "center").length,
    h1Left: document.querySelector("h1").getBoundingClientRect().left,
    ledeLeft: document.getElementById("lede").getBoundingClientRect().left,
  }));
  assert.ok(filled.banner, "error banner must be hidden");
  assert.ok(filled.lede.length > 40 && !filled.lede.includes("Loading"));
  assert.ok(filled.count >= 3 && filled.channels >= 1 && filled.colorOptions >= 2);
  assert.ok(filled.legend >= 1 && filled.measured >= 1 && filled.provenance >= 5 && filled.footerLinks >= 2);
  assert.ok(filled.note.length > 40, "the page must explain what the axes mean");
  assert.ok(filled.settingsRow, "the projection settings must be listed");
  assert.equal(filled.centered, 0, "no text may be centered");
  assert.equal(filled.h1Left, filled.ledeLeft, "header and body share a left edge");

  // 2. Real hover over a plotted point shows its crop.
  await page.locator("#plot").scrollIntoViewIfNeeded();
  await settle(page, 300);
  const first = await point(page, 3);
  await page.mouse.move(first.x, first.y);
  await settle(page, 1000);
  const hover = await page.evaluate(() => {
    const canvas = document.getElementById("hover-canvas");
    const data = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
    let lit = 0;
    for (let i = 0; i < data.length; i += 4) if (data[i] + data[i + 1] + data[i + 2] > 30) lit++;
    return { shown: !document.getElementById("hover-preview").hidden, title: document.getElementById("hover-preview-title").textContent, lit };
  });
  assert.ok(hover.shown && hover.title.includes(":") && hover.lit > 20, `hover preview: ${JSON.stringify(hover)}`);

  // 3. A click pins it; the inspector shows images, metadata and features.
  await page.mouse.click(first.x, first.y);
  await settle(page, 1000);
  assert.equal((await state(page)).pinned, 3);
  const inspector = await page.evaluate(() => ({
    pin: document.getElementById("pin-status").textContent,
    thumbs: [...document.querySelectorAll("#channel-crops img")].map((i) => [i.naturalWidth, i.naturalHeight]),
    features: document.querySelectorAll("#feature-table tbody tr").length,
    meta: document.querySelectorAll("#cell-metadata dt").length,
    size: window.cpReport.cropSize,
  }));
  assert.equal(inspector.pin, "Pinned");
  assert.ok(inspector.thumbs.length >= 1 && inspector.thumbs.every(([w, h]) => w > 0 && w === h), "crops must decode as squares");
  assert.ok(inspector.features >= 1 && inspector.meta >= 2);

  // 4. Hovering another point while pinned previews it but keeps the pin.
  const second = await point(page, 5);
  await page.mouse.move(second.x, second.y);
  await settle(page, 700);
  const compared = await state(page);
  assert.equal(compared.pinned, 3);
  assert.equal(compared.hover, 5);

  // 5. Channel mixing matches an independent decode of the same JPEG.
  const toggles = page.locator("#channel-toggles input");
  const channelCount = await toggles.count();
  for (let i = 1; i < channelCount; i++) await toggles.nth(i).uncheck();
  await page.locator("#outline-toggle").uncheck();
  await settle(page, 900);
  const mix = await page.evaluate(() => {
    const crop = document.getElementById("crop-canvas");
    const out = crop.getContext("2d").getImageData(0, 0, crop.width, crop.height).data;
    const image = document.querySelector("#channel-crops img");
    const tmp = document.createElement("canvas");
    tmp.width = crop.width; tmp.height = crop.height;
    const tc = tmp.getContext("2d");
    tc.drawImage(image, 0, 0);
    const gray = tc.getImageData(0, 0, crop.width, crop.height).data;
    const color = window.cpReport.channelColor(0);
    let worst = 0, lit = 0;
    for (let i = 0; i < out.length; i += 4) {
      for (let k = 0; k < 3; k++) worst = Math.max(worst, Math.abs(out[i + k] - Math.round(gray[i + k] * color[k] / 255)));
      if (out[i] + out[i + 1] + out[i + 2] > 30) lit++;
    }
    return { worst, lit, channels: window.cpReport.state.channels.length };
  });
  assert.equal(mix.channels, 1);
  assert.ok(mix.lit > 20, "the selected channel must draw something");
  assert.ok(mix.worst <= 1, `mixed pixels must equal gray x tint, worst error ${mix.worst}`);
  const outlineOff = await page.evaluate(() => window.cpReport.outlinePixels());
  await page.locator("#outline-toggle").check();
  await settle(page, 900);
  const outlineOn = await page.evaluate(() => window.cpReport.outlinePixels());
  assert.equal(outlineOff, 0, "no outline pixels while the outline is off");
  assert.ok(outlineOn > 4, "outline pixels appear when it is on");
  for (let i = 1; i < channelCount; i++) await toggles.nth(i).check();

  // 6. A legend key hides and restores its group, and says so.
  const all = await visibleCount(page);
  const key = page.locator("#legend button").first();
  await key.click();
  const hidden = await visibleCount(page);
  assert.ok(hidden < all, "hiding a group removes points");
  assert.equal(await key.getAttribute("aria-pressed"), "false");
  await key.click();
  assert.equal(await visibleCount(page), all);
  assert.equal(await key.getAttribute("aria-pressed"), "true");

  // 7. Coloring by a feature swaps the legend for a ramp.
  await page.locator("#color-select").selectOption({ index: (await page.locator("#color-select option").count()) - 1 });
  await settle(page, 300);
  assert.ok(await page.locator(".legend-ramp").isVisible());
  assert.ok((await page.locator(".legend-ramp").boundingBox()).width > 150, "the ramp must be readable");

  // 8. Keyboard: arrows move the pin; Escape unpins.
  await page.locator("#plot").focus();
  const before = (await state(page)).pinned;
  await page.keyboard.press("ArrowRight");
  assert.notEqual((await state(page)).pinned, before);
  await page.keyboard.press("Escape");
  assert.equal((await state(page)).pinned, -1);

  // 9. Plain wheel scrolls the page over the plot; ctrl + wheel zooms it.
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.locator("#plot").scrollIntoViewIfNeeded();
  const scrolled = await page.evaluate(() => window.scrollY);
  const origin = await point(page, 0);
  await page.mouse.move(origin.x, origin.y);
  await page.mouse.wheel(0, 300);
  await settle(page, 400);
  assert.ok((await page.evaluate(() => window.scrollY)) > scrolled, "a plain wheel must scroll the page");
  assert.equal((await state(page)).zoom, 1);
  const again = await point(page, 0);
  await page.keyboard.down("Control");
  await page.mouse.move(again.x, again.y);
  await page.mouse.wheel(0, -200);
  await page.keyboard.up("Control");
  await settle(page, 300);
  assert.ok((await state(page)).zoom > 1, "ctrl + wheel must zoom");

  // 10. A phone-width window has no sideways scrolling.
  const phone = await browser.newPage({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true });
  watch(phone);
  await phone.goto(url);
  await phone.waitForFunction(() => window.cpReport);
  await settle(phone, 800);
  const width = await phone.evaluate(() => ({ scroll: document.documentElement.scrollWidth, inner: window.innerWidth }));
  assert.ok(width.scroll <= width.inner, `phone layout overflows: ${JSON.stringify(width)}`);

  assert.deepEqual(problems, [], `browser reported problems:\n${problems.join("\n")}`);
  console.log(`Single-cell report check passed: ${filled.count} points, ${channelCount} channels, all interactions.`);
} finally {
  await browser.close();
  server.close();
}
