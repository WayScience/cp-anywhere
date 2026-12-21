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

const visiblePoints = (page) => page.evaluate(() => {
  const out = [];
  for (let i = 0; i < window.cpReport.count; i++) {
    if (!window.cpReport.visible(i)) continue;
    const p = window.cpReport.screenPoint(i);
    out.push([i, p.x, p.y]);
  }
  return out;
});
// The value nearest `target` that is at least `clearance` away from every value in `values`.
const clearOf = (values, target, clearance) => {
  for (let d = 0; d < 400; d++) {
    for (const candidate of d === 0 ? [target] : [target + d, target - d]) {
      if (values.every((v) => Math.abs(v - candidate) >= clearance)) return candidate;
    }
  }
  throw new Error("no gap between the plotted points");
};
// The spot inside the plot that is farthest from every plotted point.
const emptySpot = async (page, cells) => {
  const box = await page.locator("#plot").boundingBox();
  let best = { x: 0, y: 0, distance: 0 };
  for (let x = box.x + 80; x < box.x + box.width - 30; x += 8) {
    for (let y = box.y + 30; y < box.y + box.height - 60; y += 8) {
      const distance = Math.min(...cells.map(([, px, py]) => Math.hypot(px - x, py - y)));
      if (distance > best.distance) best = { x, y, distance };
    }
  }
  return best;
};
// Clicking a button below the plot can scroll the page; put the plot back where the loops were measured.
const restoreView = async (page) => {
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.locator("#plot").scrollIntoViewIfNeeded();
  await settle(page, 300);
};
const drawLoop = async (page, vertices) => {
  await page.mouse.move(vertices[0][0], vertices[0][1]);
  await page.mouse.down();
  for (const [x, y] of vertices.slice(1)) await page.mouse.move(x, y, { steps: 6 });
  await page.mouse.up();
};
const selected = async (page) => (await state(page)).selected;
const sameSet = (actual, expected, what) => assert.deepEqual([...actual].sort((a, b) => a - b), [...expected].sort((a, b) => a - b), what);
const galleryCanvases = (page) => page.evaluate(() => [...document.querySelectorAll("#selection-images canvas")].map((canvas) => {
  const data = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
  let lit = 0, sum = 0;
  for (let i = 0; i < data.length; i += 4) { if (data[i] + data[i + 1] + data[i + 2] > 30) lit++; sum = (sum * 31 + data[i] + 7 * data[i + 1] + 13 * data[i + 2]) % 1000003; }
  return { lit, sum };
}));

try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  watch(page);
  await page.goto(url);
  await page.waitForFunction(() => window.cpReport);
  await settle(page, 1000);

  const defaultColor = await page.locator("#color-select").inputValue();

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

  // 9. Lasso: dragging draws a loop, and every visible point inside it is selected.
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.locator("#plot").scrollIntoViewIfNeeded();
  await settle(page, 300);
  assert.ok(await page.locator("#selection-gallery").isHidden(), "no gallery before a selection");
  assert.deepEqual(await selected(page), []);
  let cells = await visiblePoints(page);
  const xs = cells.map(([, x]) => x), ys = cells.map(([, , y]) => y);
  const left = Math.min(...xs) - 15, right = Math.max(...xs) + 15, top = Math.min(...ys) - 15, bottom = Math.max(...ys) + 15;
  const midX = clearOf(xs, (left + right) / 2, 12), midY = clearOf(ys, (top + bottom) / 2, 12);

  //    a. A rectangle over the left half. The expected set is plain geometry, not the page's own test.
  await drawLoop(page, [[left, top], [midX, top], [midX, bottom], [left, bottom]]);
  await settle(page, 1200);
  const leftHalf = cells.filter(([, x]) => x < midX).map(([i]) => i);
  assert.ok(leftHalf.length >= 10 && leftHalf.length < cells.length, "the test loop must split the points");
  sameSet(await selected(page), leftHalf, "rectangle selection");
  assert.equal((await state(page)).pinned, -1, "a drag must not pin a cell");
  assert.ok(await page.locator("#selection-gallery").isVisible());
  assert.match(await page.locator("#selection-count").textContent(), new RegExp(`^${leftHalf.length} cells selected`));
  const crops = await galleryCanvases(page);
  assert.equal(crops.length, Math.min(leftHalf.length, 24), "one crop per selected cell, 24 at most");
  assert.ok(crops.every((crop) => crop.lit > 20), "every gallery crop must show the cell");

  //    b. A click still pins, and Escape clears the selection before it unpins.
  const pin = await point(page, leftHalf[0]);
  await page.mouse.click(pin.x, pin.y);
  await settle(page, 500);
  assert.equal((await state(page)).pinned, leftHalf[0]);
  sameSet(await selected(page), leftHalf, "a click keeps the selection");
  await page.locator("#plot").focus();
  await page.keyboard.press("Escape");
  assert.deepEqual(await selected(page), [], "Escape clears the selection first");
  assert.equal((await state(page)).pinned, leftHalf[0], "...and leaves the pin");
  assert.ok(await page.locator("#selection-gallery").isHidden());
  await page.keyboard.press("Escape");
  assert.equal((await state(page)).pinned, -1, "a second Escape unpins");

  //    c. A concave loop (an L): the notch must stay out.
  cells = await visiblePoints(page);
  await drawLoop(page, [[left, top], [midX, top], [midX, midY], [right, midY], [right, bottom], [left, bottom]]);
  await settle(page, 1200);
  const lShape = cells.filter(([, x, y]) => !(x > midX && y < midY)).map(([i]) => i);
  assert.ok(lShape.length < cells.length && lShape.length > leftHalf.length, "the notch must hold some points");
  sameSet(await selected(page), lShape, "concave selection");

  //    c2. A slot cut down from the top: a ray from inside the slot crosses the outline twice,
  //    which only an even/odd test gets right.
  const slotLeft = clearOf(xs, midX - 90, 12), slotRight = clearOf(xs, midX + 90, 12);
  await drawLoop(page, [[left, top], [slotLeft, top], [slotLeft, midY], [slotRight, midY], [slotRight, top], [right, top], [right, bottom], [left, bottom]]);
  await settle(page, 1200);
  const slotted = cells.filter(([, x, y]) => !(x > slotLeft && x < slotRight && y < midY)).map(([i]) => i);
  assert.ok(cells.length - slotted.length >= 3, "the slot must hold some points");
  sameSet(await selected(page), slotted, "slot selection");

  //    c3. A short wobble is not a loop: it must not open an empty gallery.
  await page.locator("#clear-selection").click();
  await restoreView(page);
  assert.deepEqual(await visiblePoints(page), cells, "restoring the view puts every point back");
  const quiet = await emptySpot(page, cells);
  await page.mouse.move(quiet.x, quiet.y);
  await page.mouse.down();
  await page.mouse.move(quiet.x + 6, quiet.y);
  await page.mouse.up();
  assert.deepEqual(await selected(page), []);
  assert.ok(await page.locator("#selection-gallery").isHidden(), "a six pixel stroke selects nothing");
  await drawLoop(page, [[left, top], [midX, top], [midX, midY], [right, midY], [right, bottom], [left, bottom]]);
  await settle(page, 1200);
  sameSet(await selected(page), lShape, "the L selection again");

  //    d. Hiding a legend group removes its points from the selection; showing it restores them.
  await page.locator("#color-select").selectOption(defaultColor);
  const withKey = await selected(page);
  const legendKey = page.locator("#legend button").first();
  await legendKey.click();
  const stillVisible = await page.evaluate((ids) => ids.filter((i) => window.cpReport.visible(i)), withKey);
  assert.ok(stillVisible.length < withKey.length, "the hidden group had selected cells");
  sameSet(await selected(page), stillVisible, "hidden groups leave the selection");
  assert.equal((await galleryCanvases(page)).length, Math.min(stillVisible.length, 24));
  await legendKey.click();
  sameSet(await selected(page), withKey, "a shown group returns to the selection");

  //    e. The gallery follows the channel toggles.
  await settle(page, 900);
  const both = (await galleryCanvases(page))[0].sum;
  await toggles.nth(1).uncheck();
  await settle(page, 900);
  const one = (await galleryCanvases(page))[0].sum;
  assert.notEqual(one, both, "turning a channel off must change the gallery crops");
  await toggles.nth(1).check();
  await settle(page, 900);
  assert.equal((await galleryCanvases(page))[0].sum, both, "...and turning it on restores them");

  const galleryWithOutline = (await galleryCanvases(page))[0].sum;
  await page.locator("#outline-toggle").uncheck();
  await settle(page, 900);
  assert.notEqual((await galleryCanvases(page))[0].sum, galleryWithOutline, "turning the outline off must change the gallery crops");
  await page.locator("#outline-toggle").check();
  await settle(page, 900);
  assert.equal((await galleryCanvases(page))[0].sum, galleryWithOutline, "...and turning it on restores them");

  //    f. The loop moves with the view; Move plot pans instead of selecting.
  const loop = await page.evaluate(() => window.cpReport.lassoScreen());
  assert.ok(loop && loop.length >= 4, "the loop is kept after it is drawn");
  const zoomBefore = (await state(page)).zoom;
  const anchor = await point(page, 0);
  await page.keyboard.down("Control");
  await page.mouse.move(anchor.x, anchor.y);
  await page.mouse.wheel(0, -200);
  await page.keyboard.up("Control");
  await settle(page, 400);
  const factor = (await state(page)).zoom / zoomBefore;
  assert.ok(factor > 1.1, "ctrl + wheel zooms");
  const zoomed = await page.evaluate(() => window.cpReport.lassoScreen());
  const wheelAt = { x: anchor.x, y: anchor.y };
  loop.forEach(([x, y], k) => {
    assert.ok(Math.abs(zoomed[k][0] - (wheelAt.x + (x - wheelAt.x) * factor)) < 0.6, "loop x follows the zoom");
    assert.ok(Math.abs(zoomed[k][1] - (wheelAt.y + (y - wheelAt.y) * factor)) < 0.6, "loop y follows the zoom");
  });
  sameSet(await selected(page), withKey, "zooming keeps the selection");
  const toggle = page.locator("#move-plot");
  assert.equal(await toggle.getAttribute("aria-pressed"), "false");
  await toggle.click();
  assert.equal(await toggle.getAttribute("aria-pressed"), "true");
  const spot = await point(page, 0);
  await drawLoop(page, [[spot.x, spot.y], [spot.x + 40, spot.y + 20]]);
  await settle(page, 300);
  const moved = await point(page, 0);
  assert.ok(Math.abs(moved.x - spot.x - 40) < 1.5 && Math.abs(moved.y - spot.y - 20) < 1.5, `Move plot pans by the drag: ${JSON.stringify([spot, moved])}`);
  sameSet(await selected(page), withKey, "panning keeps the selection");
  await toggle.click();
  assert.equal(await toggle.getAttribute("aria-pressed"), "false");
  await page.locator("#reset-view").click();
  await settle(page, 300);

  //    g. A click on empty space selects nothing; a tiny loop in a gap says so.
  await page.locator("#clear-selection").click();
  assert.deepEqual(await selected(page), []);
  assert.ok(await page.locator("#selection-gallery").isHidden(), "Clear selection hides the gallery");
  cells = await visiblePoints(page);
  const spot0 = await emptySpot(page, cells);
  assert.ok(spot0.distance > 28, `the plot needs an empty spot for this check, best was ${spot0.distance}`);
  const gapX = spot0.x, gapY = spot0.y;
  await page.mouse.click(gapX, gapY);
  assert.deepEqual(await selected(page), [], "a click is not a lasso");
  assert.ok(await page.locator("#selection-gallery").isHidden());
  await drawLoop(page, [[gapX - 10, gapY - 10], [gapX + 10, gapY - 10], [gapX + 10, gapY + 10], [gapX - 10, gapY + 10]]);
  await settle(page, 300);
  assert.deepEqual(await selected(page), []);
  assert.match(await page.locator("#selection-count").textContent(), /^0 cells selected/);
  assert.ok(await page.locator("#selection-pages").isHidden(), "no page buttons for an empty or one-page selection");
  assert.match(await page.locator("#selection-images").textContent(), /No visible cells in this area/);
  await page.locator("#clear-selection").click();

  //    h. Everything at once pages 24 at a time.
  await page.locator("#plot").scrollIntoViewIfNeeded();
  await settle(page, 300);
  cells = await visiblePoints(page);
  const around = (list, pad) => [Math.min(...list) - pad, Math.max(...list) + pad];
  const [plotLeft, plotRight] = around(cells.map(([, x]) => x), 15), [allTop, allBottom] = around(cells.map(([, , y]) => y), 15);
  await drawLoop(page, [[plotLeft, allTop], [plotRight, allTop], [plotRight, allBottom], [plotLeft, allBottom]]);
  await settle(page, 1200);
  const total = await visibleCount(page);
  assert.equal((await selected(page)).length, total);
  assert.ok(total > 48, "the example has enough cells to need several pages");
  const last = Math.ceil(total / 24);
  const counter = page.locator("#selection-count");
  assert.match(await counter.textContent(), new RegExp(`^${total} cells selected · showing 1–24$`));
  assert.ok(await page.locator("#selection-prev").isDisabled());
  await page.locator("#selection-next").click();
  assert.match(await counter.textContent(), new RegExp(`showing 25–${Math.min(48, total)}$`));
  for (let k = 2; k < last; k++) await page.locator("#selection-next").click();
  assert.match(await counter.textContent(), new RegExp(`showing ${(last - 1) * 24 + 1}–${total}$`));
  assert.ok(await page.locator("#selection-next").isDisabled());
  await settle(page, 900);
  assert.equal((await galleryCanvases(page)).length, total - (last - 1) * 24);
  await page.locator("#clear-selection").click();

  // 10. Plain wheel scrolls the page over the plot; ctrl + wheel zooms it.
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

  // 11. A phone-width window has no sideways scrolling, with a selection open too.
  const phone = await browser.newPage({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true });
  watch(phone);
  await phone.goto(url);
  await phone.waitForFunction(() => window.cpReport);
  await settle(phone, 800);
  const width = await phone.evaluate(() => ({ scroll: document.documentElement.scrollWidth, inner: window.innerWidth }));
  assert.ok(width.scroll <= width.inner, `phone layout overflows: ${JSON.stringify(width)}`);
  const small = await phone.locator("#plot").boundingBox();
  await phone.locator("#plot").scrollIntoViewIfNeeded();
  const box = await phone.locator("#plot").boundingBox();
  await phone.mouse.move(box.x + 30, box.y + 30);
  await phone.mouse.down();
  for (const [x, y] of [[box.width - 20, 30], [box.width - 20, box.height - 30], [30, box.height - 30]]) await phone.mouse.move(box.x + x, box.y + y, { steps: 5 });
  await phone.mouse.up();
  await settle(phone, 1000);
  assert.ok((await phone.evaluate(() => window.cpReport.state.selected.length)) > 0, "a loop selects cells on a phone-sized plot");
  const withGallery = await phone.evaluate(() => ({ scroll: document.documentElement.scrollWidth, inner: window.innerWidth, canvases: document.querySelectorAll("#selection-images canvas").length }));
  assert.ok(withGallery.scroll <= withGallery.inner, `phone layout overflows with a gallery: ${JSON.stringify(withGallery)}`);
  assert.ok(withGallery.canvases > 0 && small.width > 0);

  assert.deepEqual(problems, [], `browser reported problems:\n${problems.join("\n")}`);
  console.log(`Single-cell report check passed: ${filled.count} points, ${channelCount} channels, all interactions.`);
} catch (error) {
  // An assertion often fails because the page threw first; show what the browser saw.
  if (problems.length) console.error(`browser reported problems before the failure:\n${problems.join("\n")}`);
  throw error;
} finally {
  await browser.close();
  server.close();
}
