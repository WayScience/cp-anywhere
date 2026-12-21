(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const banner = $("error-banner");
  const fail = (message) => {
    banner.textContent = message;
    banner.hidden = false;
  };
  window.addEventListener("error", (event) => fail(`The report failed to run: ${event.message}`));

  let data;
  try {
    data = JSON.parse($("report-data").textContent);
  } catch (error) {
    fail(`The report data could not be read: ${error.message}`);
    return;
  }

  const points = data.points;
  const count = points.x.length;
  const CATEGORY_COLORS = ["#4f9dff", "#ffb000", "#46d17b", "#ff6b6b", "#c084fc", "#2dd4bf", "#f472b6", "#a3e635", "#fb923c", "#94a3b8"];
  const RAMP = ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"];
  const MARGIN = {left: 56, right: 16, top: 16, bottom: 44};

  const state = {
    colorKey: "none",
    hidden: new Set(),
    channels: new Set(data.channels.map((c) => c.name)),
    outline: data.outlines,
    hover: -1,
    pinned: -1,
    movePlot: false,
    view: {k: 1, tx: 0, ty: 0},
    screen: null,
    order: [],
  };

  const bounds = (() => {
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (let i = 0; i < count; i++) {
      minX = Math.min(minX, points.x[i]); maxX = Math.max(maxX, points.x[i]);
      minY = Math.min(minY, points.y[i]); maxY = Math.max(maxY, points.y[i]);
    }
    const padX = (maxX - minX || 1) * 0.05, padY = (maxY - minY || 1) * 0.05;
    return {minX: minX - padX, maxX: maxX + padX, minY: minY - padY, maxY: maxY + padY};
  })();

  // Text and tables are always set with textContent: metadata comes from the user's files.
  const el = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const fmt = (v) => (v === null || v === undefined ? "n/a" : Math.abs(v) >= 1e5 || (v !== 0 && Math.abs(v) < 1e-3) ? v.toExponential(3) : String(Number(v.toPrecision(5))));
  const plural = (n, word) => `${n.toLocaleString()} ${word}${n === 1 ? "" : "s"}`;

  // ---- color options ------------------------------------------------------
  const options = [{key: "none", label: "Nothing (single color)", kind: "none"}];
  for (const column of data.meta_columns) if (column.colorable) options.push({key: `m:${column.name}`, label: column.name, kind: "category", column});
  data.features.forEach((feature, index) => options.push({key: `f:${index}`, label: `${feature.name} (feature)`, kind: "continuous", feature}));
  // Prefer the metadata column with the fewest groups (treatment before well before image).
  const categories = options.filter((o) => o.kind === "category");
  const fewest = (list) => list.slice().sort((a, b) => a.column.values.length - b.column.values.length)[0];
  const defaultOption = fewest(categories.filter((o) => o.column.name !== "image_id")) || fewest(categories) || options[0];
  state.colorKey = defaultOption.key;

  const lerp = (a, b, t) => a + (b - a) * t;
  const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  const ramp = (t) => {
    const s = Math.min(Math.max(t, 0), 1) * (RAMP.length - 1);
    const i = Math.min(Math.floor(s), RAMP.length - 2);
    const a = hex(RAMP[i]), b = hex(RAMP[i + 1]);
    return `rgb(${a.map((v, j) => Math.round(lerp(v, b[j], s - i))).join(",")})`;
  };
  const categoryColor = (index) => (index < CATEGORY_COLORS.length ? CATEGORY_COLORS[index] : `hsl(${(index * 137.5) % 360} 62% 62%)`);
  const featureRange = new Map();
  const rangeOf = (feature) => {
    if (!featureRange.has(feature)) {
      const finite = feature.values.filter((v) => v !== null);
      featureRange.set(feature, finite.length ? [Math.min(...finite), Math.max(...finite)] : [0, 1]);
    }
    return featureRange.get(feature);
  };
  const option = () => options.find((o) => o.key === state.colorKey);
  const pointColor = (i) => {
    const o = option();
    if (o.kind === "category") return categoryColor(o.column.codes[i]);
    if (o.kind === "continuous") {
      const v = o.feature.values[i];
      if (v === null) return "#666";
      const [lo, hi] = rangeOf(o.feature);
      return ramp(hi > lo ? (v - lo) / (hi - lo) : 0.5);
    }
    return "#7cb7ff";
  };
  const isVisible = (i) => {
    const o = option();
    return o.kind !== "category" || !state.hidden.has(o.column.codes[i]);
  };

  // ---- plot -----------------------------------------------------------------
  const canvas = $("plot");
  const ctx = canvas.getContext("2d");
  let cssW = 0, cssH = 0, dpr = 1;
  let drag = null, frame = 0;

  const resize = () => {
    drag = null;
    const rect = canvas.getBoundingClientRect();
    dpr = window.devicePixelRatio || 1;
    cssW = rect.width; cssH = rect.height;
    canvas.width = Math.max(1, Math.round(cssW * dpr));
    canvas.height = Math.max(1, Math.round(cssH * dpr));
    draw();
  };
  const plotW = () => Math.max(1, cssW - MARGIN.left - MARGIN.right);
  const plotH = () => Math.max(1, cssH - MARGIN.top - MARGIN.bottom);
  // Data coordinates <-> canvas pixels. A lasso is kept in data coordinates so it moves with the view.
  const project = (x, y) => ({
    x: MARGIN.left + (x - bounds.minX) / (bounds.maxX - bounds.minX) * plotW() * state.view.k + state.view.tx,
    y: MARGIN.top + (1 - (y - bounds.minY) / (bounds.maxY - bounds.minY)) * plotH() * state.view.k + state.view.ty,
  });
  const unproject = ({x, y}) => ({
    x: bounds.minX + (x - MARGIN.left - state.view.tx) / (plotW() * state.view.k) * (bounds.maxX - bounds.minX),
    y: bounds.minY + (1 - (y - MARGIN.top - state.view.ty) / (plotH() * state.view.k)) * (bounds.maxY - bounds.minY),
  });
  const toScreen = (i) => project(points.x[i], points.y[i]);
  const clampToPlot = ({x, y}) => ({
    x: Math.min(Math.max(x, MARGIN.left), MARGIN.left + plotW()),
    y: Math.min(Math.max(y, MARGIN.top), MARGIN.top + plotH()),
  });
  // Even/odd ray crossing: matches the fill of the drawn loop, including concave loops.
  const insideLoop = (x, y, loop) => {
    let inside = false;
    for (let i = 0, j = loop.length - 1; i < loop.length; j = i++) {
      const a = loop[i], b = loop[j];
      if ((a.y > y) !== (b.y > y) && x < a.x + (y - a.y) * (b.x - a.x) / (b.y - a.y)) inside = !inside;
    }
    return inside;
  };
  // The lasso: `region` is the finished loop in data coordinates, `ids` the visible points inside it.
  const lasso = {region: null, ids: [], page: 0};
  const PAGE = 24;
  const radius = () => (count > 5000 ? 2.4 : 3.6);

  const draw = () => {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);
    ctx.save();
    ctx.beginPath();
    ctx.rect(MARGIN.left, MARGIN.top, plotW(), plotH());
    ctx.clip();
    state.screen = new Array(count);
    const r = radius();
    const loop = drag && drag.path && drag.moved ? drag.path : lasso.region && lasso.region.map((v) => project(v.x, v.y));
    if (loop && loop.length > 1) {
      ctx.beginPath();
      ctx.moveTo(loop[0].x, loop[0].y);
      for (const {x, y} of loop.slice(1)) ctx.lineTo(x, y);
      ctx.closePath();
      ctx.fillStyle = "#86dbce25"; ctx.fill("evenodd");
      ctx.strokeStyle = "#86dbce"; ctx.lineWidth = 1.5; ctx.stroke();
    }
    ctx.globalAlpha = 0.85;
    for (let i = 0; i < count; i++) {
      const p = toScreen(i);
      state.screen[i] = p;
      if (!isVisible(i)) continue;
      if (p.x < MARGIN.left - r || p.x > cssW || p.y < MARGIN.top - r || p.y > cssH) continue;
      ctx.fillStyle = pointColor(i);
      ctx.beginPath();
      ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
    ctx.strokeStyle = "#86dbce"; ctx.lineWidth = 1.2;
    for (const i of lasso.ids) {
      const p = state.screen[i];
      if (p.x < MARGIN.left - r || p.x > cssW || p.y < MARGIN.top - r || p.y > cssH) continue;
      ctx.beginPath(); ctx.arc(p.x, p.y, r + 2.5, 0, Math.PI * 2); ctx.stroke();
    }
    for (const [i, color, width] of [[state.hover, "#ffffff", 2], [state.pinned, "#ffd166", 3]]) {
      if (i < 0 || !isVisible(i)) continue;
      const p = state.screen[i];
      ctx.strokeStyle = color; ctx.lineWidth = width;
      ctx.beginPath(); ctx.arc(p.x, p.y, r + 4, 0, Math.PI * 2); ctx.stroke();
    }
    ctx.restore();
    ctx.strokeStyle = "#2a3140"; ctx.lineWidth = 1;
    ctx.strokeRect(MARGIN.left + 0.5, MARGIN.top + 0.5, plotW(), plotH());
    ctx.fillStyle = "#a3adbf"; ctx.font = "13px system-ui, sans-serif";
    ctx.textAlign = "center"; ctx.textBaseline = "alphabetic";
    ctx.fillText(data.projection.axes[0], MARGIN.left + plotW() / 2, cssH - 12);
    ctx.save();
    ctx.translate(16, MARGIN.top + plotH() / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillText(data.projection.axes[1], 0, 0);
    ctx.restore();
    $("zoom-label").textContent = `${Math.round(state.view.k * 100)}%`;
  };

  const nearest = (clientX, clientY) => {
    const rect = canvas.getBoundingClientRect();
    const mx = clientX - rect.left, my = clientY - rect.top;
    let best = -1, bestD = (radius() + 6) ** 2;
    for (let i = 0; i < count; i++) {
      if (!isVisible(i) || !state.screen) continue;
      const dx = state.screen[i].x - mx, dy = state.screen[i].y - my;
      const d = dx * dx + dy * dy;
      if (d <= bestD) { best = i; bestD = d; }
    }
    return best;
  };

  const zoomAt = (factor, cx, cy) => {
    if (drag && drag.path) return;
    const old = state.view.k;
    const k = Math.min(Math.max(old * factor, 1), 40);
    const f = k / old;
    state.view.tx = (cx - MARGIN.left) - ((cx - MARGIN.left) - state.view.tx) * f;
    state.view.ty = (cy - MARGIN.top) - ((cy - MARGIN.top) - state.view.ty) * f;
    state.view.k = k;
    if (k === 1) { state.view.tx = 0; state.view.ty = 0; }
    draw();
  };

  // ---- crops ----------------------------------------------------------------
  const imageCache = new Map();
  const loadImage = (url) => {
    if (!imageCache.has(url)) {
      imageCache.set(url, new Promise((resolve, reject) => {
        const image = new Image();
        image.onload = () => resolve(image);
        image.onerror = () => reject(new Error(`Could not load ${url}`));
        image.src = url;
      }));
    }
    return imageCache.get(url);
  };
  const cropUrl = (channel, i) => `assets/crops/${channel.dir}/${points.stem[i]}.jpg`;
  const outlineUrl = (i) => `assets/outlines/${points.stem[i]}.png`;
  const scratch = document.createElement("canvas");

  const renderCrop = async (target, i) => {
    const token = (target._token = (target._token || 0) + 1);
    const size = data.crop_size;
    target.width = size; target.height = size;
    const out = target.getContext("2d");
    out.fillStyle = "#000"; out.fillRect(0, 0, size, size);
    scratch.width = size; scratch.height = size;
    const mix = scratch.getContext("2d");
    try {
      for (const channel of data.channels) {
        if (!state.channels.has(channel.name)) continue;
        const image = await loadImage(cropUrl(channel, i));
        if (target._token !== token) return;
        mix.globalCompositeOperation = "source-over";
        mix.drawImage(image, 0, 0);
        mix.globalCompositeOperation = "multiply";
        mix.fillStyle = channel.color; mix.fillRect(0, 0, size, size);
        out.globalCompositeOperation = "lighter";
        out.drawImage(scratch, 0, 0);
      }
      out.globalCompositeOperation = "source-over";
      if (state.outline && data.outlines) {
        const image = await loadImage(outlineUrl(i));
        if (target._token !== token) return;
        out.drawImage(image, 0, 0);
      }
    } catch (error) {
      fail(error.message);
    }
  };

  // ---- inspector --------------------------------------------------------------
  const percentile = (feature, v) => {
    if (v === null) return null;
    let below = 0, total = 0;
    for (const other of feature.values) { if (other === null) continue; total++; if (other < v) below++; }
    return total ? below / total : null;
  };
  const metaRows = (i) => {
    const rows = [["Image", points.image_id[i]], ["Object", `${data.scope} ${points.object_id[i]}`]];
    for (const column of data.meta_columns) if (column.name !== "image_id") rows.push([column.name, column.values[column.codes[i]]]);
    return rows;
  };
  const showInspector = (i) => {
    const pinned = state.pinned >= 0;
    $("pin-status").textContent = pinned ? "Pinned" : i >= 0 ? "Preview" : "Unpinned";
    $("pin-status").classList.toggle("pinned", pinned);
    $("unpin-cell").disabled = !pinned;
    $("inspector-hint").hidden = i >= 0;
    const meta = $("cell-metadata"), table = $("feature-table").tBodies[0], crops = $("channel-crops");
    meta.replaceChildren(); table.replaceChildren(); crops.replaceChildren();
    if (i < 0) {
      $("cell-id").textContent = "No object selected";
      const blank = $("crop-canvas"); blank.width = data.crop_size; blank.height = data.crop_size;
      blank.getContext("2d").clearRect(0, 0, blank.width, blank.height);
      return;
    }
    $("cell-id").textContent = points.cell_id[i];
    for (const [name, value] of metaRows(i)) { meta.append(el("dt", "", name), el("dd", "", value === "" ? "n/a" : value)); }
    for (const channel of data.channels) {
      const figure = el("figure"), image = new Image();
      image.alt = `${channel.name} channel crop`; image.src = cropUrl(channel, i);
      figure.append(image, el("figcaption", "", channel.name));
      crops.append(figure);
    }
    for (const feature of data.features) {
      const v = feature.values[i], p = percentile(feature, v);
      const row = el("tr"), rank = el("td", "num");
      if (p !== null) {
        const bar = el("span", "rank-bar"); bar.style.width = `${Math.round(p * 48)}px`;
        rank.append(bar, document.createTextNode(`${Math.round(p * 100)}%`));
      } else rank.textContent = "n/a";
      row.append(el("td", "", feature.name), el("td", "num", fmt(v)), rank);
      table.append(row);
    }
    renderCrop($("crop-canvas"), i);
  };
  const refreshInspector = () => showInspector(state.pinned >= 0 ? state.pinned : state.hover);

  const select = (i) => { state.pinned = i; draw(); refreshInspector(); };
  const visibleOrder = () => {
    const ids = [];
    for (let i = 0; i < count; i++) if (isVisible(i)) ids.push(i);
    return ids.sort((a, b) => points.x[a] - points.x[b] || a - b);
  };
  const step = (direction) => {
    const ids = visibleOrder();
    if (!ids.length) return;
    const at = ids.indexOf(state.pinned);
    select(ids[at < 0 ? (direction > 0 ? 0 : ids.length - 1) : (at + direction + ids.length) % ids.length]);
  };

  // ---- hover preview ------------------------------------------------------------
  const preview = $("hover-preview");
  const movePreview = (clientX, clientY) => {
    const w = preview.offsetWidth || 180, h = preview.offsetHeight || 200;
    preview.style.left = `${Math.min(Math.max(8, clientX + 16), window.innerWidth - w - 8)}px`;
    preview.style.top = `${Math.min(Math.max(8, clientY + 16), window.innerHeight - h - 8)}px`;
  };
  const setHover = (i, clientX, clientY) => {
    if (i !== state.hover) {
      state.hover = i; draw();
      if (state.pinned < 0) refreshInspector();
    }
    if (i < 0) { preview.hidden = true; return; }
    $("hover-preview-title").textContent = points.cell_id[i];
    renderCrop($("hover-canvas"), i);
    preview.hidden = false;
    movePreview(clientX, clientY);
  };

  // ---- lasso and selection gallery ----------------------------------------------
  const localPoint = (event) => {
    const rect = canvas.getBoundingClientRect();
    return {x: event.clientX - rect.left, y: event.clientY - rect.top};
  };
  const renderGallery = () => {
    const gallery = $("selection-gallery"), box = $("selection-images");
    gallery.hidden = lasso.region === null;
    box.replaceChildren();
    if (gallery.hidden) { $("selection-count").textContent = ""; return; }
    const total = lasso.ids.length, start = lasso.page * PAGE, end = Math.min(start + PAGE, total);
    $("selection-count").textContent = `${plural(total, "cell")} selected` + (total > PAGE ? ` · showing ${(start + 1).toLocaleString()}–${end.toLocaleString()}` : "");
    $("selection-pages").hidden = total <= PAGE;
    $("selection-prev").disabled = start === 0;
    $("selection-next").disabled = end >= total;
    if (!total) { box.append(el("p", "microcopy", "No visible cells in this area. Draw another loop.")); return; }
    for (const i of lasso.ids.slice(start, end)) {
      const figure = el("figure", "selection-figure"), crop = el("canvas", "crop-canvas");
      crop.setAttribute("aria-label", `Mixed channel crop of ${points.cell_id[i]}`);
      const caption = el("figcaption", "", points.cell_id[i]);
      caption.title = points.cell_id[i];
      figure.append(crop, caption);
      box.append(figure);
      renderCrop(crop, i);
    }
  };
  // The selection is the visible points inside the loop, so hiding a legend group removes its
  // points and showing the group brings them back.
  const refreshSelection = () => {
    const before = lasso.ids.length;
    lasso.ids = [];
    if (lasso.region) {
      for (let i = 0; i < count; i++) if (isVisible(i) && insideLoop(points.x[i], points.y[i], lasso.region)) lasso.ids.push(i);
    }
    if (lasso.ids.length !== before) lasso.page = 0;
    renderGallery();
    draw();
  };
  const clearSelection = () => { lasso.region = null; lasso.page = 0; refreshSelection(); };
  const setMovePlot = (on) => {
    state.movePlot = on;
    drag = null;
    $("move-plot").setAttribute("aria-pressed", String(on));
    $("plot-help").textContent = on ? MOVE_HELP : LASSO_HELP;
    canvas.style.cursor = on ? "grab" : "crosshair";
    setHover(-1, 0, 0);
  };

  canvas.addEventListener("pointerdown", (event) => {
    if (drag || (event.button !== undefined && event.button !== 0)) return;
    cancelAnimationFrame(frame);
    canvas.setPointerCapture(event.pointerId);
    drag = {id: event.pointerId, x: event.clientX, y: event.clientY, tx: state.view.tx, ty: state.view.ty, moved: false,
      path: state.movePlot ? null : [clampToPlot(localPoint(event))]};
  });
  canvas.addEventListener("pointermove", (event) => {
    if (drag) {
      if (drag.id !== event.pointerId) return;
      const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
      if (!drag.moved && Math.abs(dx) + Math.abs(dy) > 4) { drag.moved = true; setHover(-1, 0, 0); }
      if (drag.path) {
        const at = clampToPlot(localPoint(event)), last = drag.path[drag.path.length - 1];
        if (Math.hypot(at.x - last.x, at.y - last.y) >= 3) { drag.path.push(at); if (drag.moved) draw(); }
      } else if (drag.moved && state.view.k > 1) {
        state.view.tx = drag.tx + dx; state.view.ty = drag.ty + dy; draw();
      }
      return;
    }
    const {clientX, clientY} = event;
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => setHover(nearest(clientX, clientY), clientX, clientY));
  });
  canvas.addEventListener("pointerup", (event) => {
    if (!drag || drag.id !== event.pointerId) return;
    const {moved, path} = drag;
    drag = null;
    if (!moved) {
      const hit = nearest(event.clientX, event.clientY);
      if (hit >= 0) select(hit); else if (state.pinned >= 0) select(-1);
    } else if (path) {
      if (path.length >= 3) {
        path.push(clampToPlot(localPoint(event)));
        lasso.region = path.map(unproject);
        lasso.page = 0;
        refreshSelection();
      } else draw();
    }
  });
  const cancelDrag = (event) => {
    if (!drag || drag.id !== event.pointerId) return;
    drag = null; draw();
  };
  canvas.addEventListener("pointercancel", cancelDrag);
  canvas.addEventListener("lostpointercapture", cancelDrag);
  canvas.addEventListener("pointerleave", () => { if (!drag) setHover(-1, 0, 0); });
  // Plain scrolling must still scroll the page; only ctrl/cmd + wheel zooms.
  canvas.addEventListener("wheel", (event) => {
    if (!(event.ctrlKey || event.metaKey)) return;
    event.preventDefault();
    const rect = canvas.getBoundingClientRect();
    zoomAt(event.deltaY < 0 ? 1.25 : 0.8, event.clientX - rect.left, event.clientY - rect.top);
  }, {passive: false});
  canvas.addEventListener("keydown", (event) => {
    if (event.key === "ArrowRight") { event.preventDefault(); step(1); }
    else if (event.key === "ArrowLeft") { event.preventDefault(); step(-1); }
    else if (event.key === "+" || event.key === "=") zoomAt(1.25, MARGIN.left + plotW() / 2, MARGIN.top + plotH() / 2);
    else if (event.key === "-") zoomAt(0.8, MARGIN.left + plotW() / 2, MARGIN.top + plotH() / 2);
    else if (event.key === "Escape") {
      // Cancel a loop being drawn, then clear a finished one, then unpin.
      if (drag && drag.path) { drag = null; draw(); }
      else if (lasso.region) clearSelection();
      else select(-1);
    }
  });
  $("zoom-in").addEventListener("click", () => zoomAt(1.25, MARGIN.left + plotW() / 2, MARGIN.top + plotH() / 2));
  $("zoom-out").addEventListener("click", () => zoomAt(0.8, MARGIN.left + plotW() / 2, MARGIN.top + plotH() / 2));
  $("reset-view").addEventListener("click", () => { state.view = {k: 1, tx: 0, ty: 0}; draw(); });
  $("previous-cell").addEventListener("click", () => step(-1));
  $("next-cell").addEventListener("click", () => step(1));
  $("unpin-cell").addEventListener("click", () => select(-1));
  $("move-plot").addEventListener("click", () => setMovePlot(!state.movePlot));
  $("clear-selection").addEventListener("click", () => { clearSelection(); $("move-plot").focus(); });
  $("selection-prev").addEventListener("click", () => { lasso.page--; renderGallery(); });
  $("selection-next").addEventListener("click", () => { lasso.page++; renderGallery(); });
  const LASSO_HELP = $("plot-help").textContent;
  const MOVE_HELP = "Drag to move the plot (zoom in first) · click or tap to pin · turn off Move plot to select cells";

  // ---- legend and controls -----------------------------------------------------
  const buildLegend = () => {
    const legend = $("legend"), o = option();
    legend.replaceChildren();
    $("legend-title").textContent = o.kind === "none" ? "Points" : o.kind === "category" ? o.label : o.feature.name;
    $("legend-hint").textContent = o.kind === "category" ? "Click a key to hide or show its points." : o.kind === "continuous" ? "Gray points have no value for this feature." : "";
    if (o.kind === "category") {
      const shown = new Map();
      o.column.values.forEach((value, code) => shown.set(code, value));
      const counts = new Array(o.column.values.length).fill(0);
      for (const code of o.column.codes) counts[code]++;
      for (const [code, value] of shown) {
        const button = el("button", `legend-item${state.hidden.has(code) ? " off" : ""}`);
        button.type = "button";
        button.setAttribute("aria-pressed", String(!state.hidden.has(code)));
        button.dataset.key = value;
        const dot = el("span", "legend-dot"); dot.style.background = categoryColor(code);
        button.append(dot, document.createTextNode(`${value === "" ? "(blank)" : value} · ${counts[code].toLocaleString()}`));
        button.addEventListener("click", () => {
          if (state.hidden.has(code)) state.hidden.delete(code); else state.hidden.add(code);
          if (state.pinned >= 0 && !isVisible(state.pinned)) state.pinned = -1;
          buildLegend(); refreshSelection(); refreshInspector();
        });
        legend.append(button);
      }
    } else if (o.kind === "continuous") {
      const [lo, hi] = rangeOf(o.feature);
      const bar = el("div", "legend-ramp");
      bar.style.background = `linear-gradient(90deg, ${RAMP.join(",")})`;
      const scale = el("div", "legend-scale");
      scale.append(el("span", "", `${fmt(lo)} (lowest)`), el("span", "", `${fmt(hi)} (highest)`));
      const wrap = el("div", "legend-continuous"); wrap.append(bar, scale);
      legend.append(wrap);
    }
  };

  const colorSelect = $("color-select");
  for (const o of options) { const node = el("option", "", o.label); node.value = o.key; colorSelect.append(node); }
  colorSelect.value = state.colorKey;
  colorSelect.addEventListener("change", () => {
    state.colorKey = colorSelect.value; state.hidden.clear();
    buildLegend(); refreshSelection();
  });

  const toggles = $("channel-toggles");
  for (const channel of data.channels) {
    const label = el("label", "channel-toggle");
    const box = el("input"); box.type = "checkbox"; box.checked = true; box.id = `channel-${channel.dir}`;
    const swatch = el("span", "swatch"); swatch.style.background = channel.color; swatch.setAttribute("aria-hidden", "true");
    label.append(box, swatch, document.createTextNode(channel.name));
    box.addEventListener("change", () => {
      if (box.checked) state.channels.add(channel.name); else state.channels.delete(channel.name);
      refreshInspector(); renderGallery();
    });
    toggles.append(label);
  }
  if (data.outlines) {
    $("outline-row").hidden = false;
    $("outline-toggle").addEventListener("change", (event) => { state.outline = event.target.checked; refreshInspector(); renderGallery(); });
  }

  // ---- static sections -----------------------------------------------------------
  const s = data.summary;
  $("title-text").textContent = data.title;
  const link = $("title-link"); link.href = data.repository_url;
  document.title = data.title;
  const sampled = data.sampling.sampled ? ` (a random sample of ${s.population.toLocaleString()}, seed ${data.sampling.seed})` : "";
  $("lede").textContent = `${plural(s.displayed, "object")} from the ${data.scope} object set${sampled}, taken from ${plural(s.images, "image")}. ` +
    `${plural(s.features_total, "feature")} were measured per object across ${plural(data.channels.length, "channel")} (${data.channels.map((c) => c.name).join(", ")}). ` +
    `Each point is one object, placed by ${data.projection.label}; nearby points have similar measurements.`;
  $("plot-title").textContent = data.projection.label;
  const NOTES = {
    umap: "UMAP keeps near neighbors close. Distances between groups, the size of a group and the empty space between groups are not measurements, and the axes have no units.",
    pca: "PCA axes are straight combinations of the features, so distances along one axis compare. The share of variance each axis holds is in its label.",
    supplied: "These coordinates were supplied by the person who built this report, not computed by it.",
  };
  $("projection-note").textContent = NOTES[data.projection.method] || "";
  $("plot-count").textContent = `${count.toLocaleString()} points`;

  const measured = $("measurements-table").tBodies[0];
  for (const row of data.measurements) measured.append((() => { const tr = el("tr"); tr.append(el("td", "", row.scope), el("td", "", row.family), el("td", "num", String(row.features))); return tr; })());
  $("measurements-intro").textContent = `Families are the first part of each CellProfiler-style feature name. The plot uses the ${s.features_total.toLocaleString()} features measured for ${data.scope} objects in every image (those that vary between the displayed objects); the inspector lists the ${data.features.length} that best track the plot's axes.`;

  const provenance = $("provenance");
  const addRow = (name, value) => provenance.append(el("dt", "", name), el("dd", "", value));
  $("provenance-intro").textContent = data.settings.length
    ? "Settings recorded by the person who built this report, then what the builder itself used."
    : "No segmentation or measurement settings were recorded for this report. The builder used:";
  for (const [k, v] of data.settings) addRow(k, v);
  addRow("Object set shown", data.scope);
  addRow("Projection", `${data.projection.label}${data.projection.explained_variance ? `; the two axes hold ${data.projection.explained_variance.map((v) => `${Math.round(v * 100)}%`).join(" and ")} of the variance` : ""}`);
  const settings = Object.entries(data.projection.parameters || {}).map(([key, value]) => `${key.replace(/_/g, " ")}: ${value}`);
  if (settings.length) addRow("Projection settings", settings.join(" · "));
  addRow("Sampling", data.sampling.sampled ? `${s.displayed.toLocaleString()} of ${s.population.toLocaleString()} objects, random, seed ${data.sampling.seed}` : `all ${s.population.toLocaleString()} objects`);
  for (const channel of data.channels) addRow(`${channel.name} display range`, `${fmt(channel.low)} to ${fmt(channel.high)} (raw pixel units, shared by every crop)`);
  if (s.empty_ids) addRow("Left out", `${s.empty_ids.toLocaleString()} measured label IDs have no pixels, so they are not objects`);
  if (s.clipped_objects) addRow("Larger than the crop", `${s.clipped_objects.toLocaleString()} objects extend past the crop edge`);
  for (const [k, v] of data.provenance) addRow(k, v);

  const footer = $("footer");
  footer.append(document.createTextNode("Sources: "));
  data.sources.forEach((source, index) => {
    if (index) footer.append(document.createTextNode(" · "));
    const a = el("a", "", source.label); a.href = source.url; a.target = "_blank"; a.rel = "noopener noreferrer";
    footer.append(a);
  });
  footer.append(document.createTextNode(". Crops are display derivatives (JPEG), not quantitative intensity data."));

  buildLegend();
  new ResizeObserver(resize).observe(canvas);
  resize();
  showInspector(-1);

  // A small read-only handle for automated checks.
  window.cpReport = {
    get state() { return {pinned: state.pinned, hover: state.hover, colorKey: state.colorKey, hidden: [...state.hidden], channels: [...state.channels], outline: state.outline, zoom: state.view.k, selected: [...lasso.ids], movePlot: state.movePlot}; },
    // The finished loop in page (client) pixels; null when nothing is selected.
    lassoScreen: () => {
      if (!lasso.region) return null;
      const rect = canvas.getBoundingClientRect();
      return lasso.region.map((v) => { const p = project(v.x, v.y); return [rect.left + p.x, rect.top + p.y]; });
    },
    count,
    cropSize: data.crop_size,
    channelColor: (i) => hex(data.channels[i].color),
    // Amber outline pixels in the inspector crop; -1 when the browser blocks pixel reads (file://).
    outlinePixels: () => {
      try {
        const crop = $("crop-canvas");
        const pixels = crop.getContext("2d").getImageData(0, 0, crop.width, crop.height).data;
        let n = 0;
        for (let i = 0; i < pixels.length; i += 4) if (pixels[i] === 255 && pixels[i + 1] === 196 && pixels[i + 2] === 0) n++;
        return n;
      } catch (error) { return -1; }
    },
    screenPoint: (i) => { const r = canvas.getBoundingClientRect(); const p = state.screen[i]; return {x: r.left + p.x, y: r.top + p.y}; },
    visible: (i) => isVisible(i),
  };
})();
