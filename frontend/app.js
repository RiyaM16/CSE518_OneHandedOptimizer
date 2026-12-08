"use strict";
const $ = (id) => document.getElementById(id);
let screenshotData = null; // data URL of the uploaded screenshot
let screenshotImg = null;
let lastPayload = null;

function setStatus(msg, isError = false) {
  const el = $("status");
  el.textContent = msg;
  el.className = isError ? "error" : "";
}

async function api(path, body, expect = "json") {
  const res = await fetch(path, {
    method: body ? "POST" : "GET",
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    let msg = res.statusText;
    try { msg = (await res.json()).error || msg; } catch (_) { /* ignore */ }
    throw new Error(msg);
  }
  return expect === "blob" ? res.blob() : res.json();
}

function parseConfig() {
  let cfg;
  try { cfg = JSON.parse($("json-input").value || "{}"); }
  catch (e) { throw new Error("Elements JSON is not valid JSON: " + e.message); }
  if (Array.isArray(cfg)) cfg = { elements: cfg };
  if (!cfg.elements || !cfg.elements.length) throw new Error("Add at least one element to the JSON.");
  cfg.device = {
    width: Number($("dev-w").value), height: Number($("dev-h").value), hand: $("hand").value,
  };
  cfg.app_category = $("category").value || null;
  return cfg;
}

function buildPayload() {
  const p = parseConfig();
  if (screenshotData) p.screenshot_data = screenshotData;
  return p;
}

function card(k, v) {
  const d = document.createElement("div");
  d.className = "card";
  const kk = document.createElement("div"); kk.className = "k"; kk.textContent = k;
  const vv = document.createElement("div"); vv.className = "v"; vv.textContent = v;
  d.append(kk, vv);
  return d;
}

function render(r) {
  $("results").hidden = false;
  const w = $("warnings"); w.replaceChildren();
  (r.warnings || []).forEach((t) => { const d = document.createElement("div"); d.className = "warn"; d.textContent = t; w.append(d); });

  const s = r.summary, f1 = (x) => x.toFixed(0);
  const priorityGroup = "Frequent elements";
  const easyGroup = "Frequent in easy zone";
  $("cards").replaceChildren(
    card("Mean reachability", `${f1(s.mean_reach_before)} → ${f1(s.mean_reach_after)}`),
    card(priorityGroup, `${f1(s.freq_mean_reach_before)} → ${f1(s.freq_mean_reach_after)}`),
    card(easyGroup, `${f1(s.freq_pct_easy_before)}% → ${f1(s.freq_pct_easy_after)}%`),
    card("Elements moved", `${s.n_moved} of ${s.n_movable}`),
    card("Analysis time", `${r.elapsed_s}s`),
  );
  $("img-before").src = "data:image/png;base64," + r.images.before;
  $("img-after").src = "data:image/png;base64," + r.images.after;

  const ul = $("recs"); ul.replaceChildren();
  if (!r.recommendations.length) {
    const li = document.createElement("li");
    li.textContent = "No changes recommended - frequent elements are already easy to reach.";
    ul.append(li);
  }
  r.recommendations.forEach((rec) => {
    const li = document.createElement("li");
    const tag = document.createElement("span"); tag.className = "tag"; tag.textContent = rec.action;
    li.append(tag, document.createTextNode(rec.suggestion));
    ul.append(li);
  });

  const tb = $("elements-table").querySelector("tbody"); tb.replaceChildren();
  $("elements-table").querySelector("thead th:nth-child(3)").textContent = "P(frequent)";
  $("result-legend").textContent = "Blue = thumb reach (darker = easier). Box colour: red = rarely used, green = frequently used. Dashed boxes and arrows show recommended moves.";
  r.elements.map((e, i) => ({ e, a: r.optimized_elements[i] }))
    .sort((x, y) => y.e.mismatch_score - x.e.mismatch_score)
    .forEach(({ e, a }) => {
      const tr = document.createElement("tr");
      [e.label, e.type, (e.priority_score * 100).toFixed(0) + "%", e.reachability_score.toFixed(0),
        a.reachability_score.toFixed(0), e.status].forEach((v, i) => {
        const td = document.createElement("td"); td.textContent = v;
        if (i === 5) td.className = e.status;
        tr.append(td);
      });
      tb.append(tr);
    });
  $("btn-pdf").disabled = false; $("btn-json").disabled = false;
}

async function analyze() {
  try {
    lastPayload = buildPayload();
  } catch (e) { setStatus(e.message, true); return; }
  $("btn-analyze").disabled = true; setStatus("Analyzing...");
  try {
    render(await api("/api/analyze", lastPayload));
    setStatus("Done.");
  } catch (e) { setStatus("Error: " + e.message, true); }
  finally { $("btn-analyze").disabled = false; }
}

function download(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

async function exportAs(path, name) {
  if (!lastPayload) return;
  setStatus("Preparing download...");
  try { download(await api(path, lastPayload, "blob"), name); setStatus("Done."); }
  catch (e) { setStatus("Error: " + e.message, true); }
}

// ----------------------------------------------------------------- samples
async function loadSamples() {
  try {
    const list = await api("/api/samples");
    list.forEach((s) => {
      const o = document.createElement("option"); o.value = s.app;
      o.textContent = `${s.app} (${s.screen})`;
      $("sample-select").append(o);
    });
  } catch (e) { setStatus("Could not load samples: " + e.message, true); }
}

async function loadSample(name) {
  if (!name) return;
  try {
    const s = await api("/api/samples/" + encodeURIComponent(name));
    $("dev-w").value = s.device.width; $("dev-h").value = s.device.height; $("hand").value = s.device.hand;
    $("category").value = s.app_category || "";
    $("json-input").value = JSON.stringify({ app: s.app, elements: s.elements }, null, 1);
    screenshotData = null; screenshotImg = null; $("annot").hidden = true; $("file-input").value = "";
    setStatus(`Loaded ${name}. Review the element boxes, then click Analyze.`);
  } catch (e) { setStatus("Error: " + e.message, true); }
}

// ----------------------------------------------------------------- annotator
function currentElements() {
  try { const c = JSON.parse($("json-input").value || "{}"); return Array.isArray(c) ? c : (c.elements || []); }
  catch (_) { return []; }
}

function redrawAnnot(drag) {
  const cv = $("annot-canvas"), ctx = cv.getContext("2d");
  if (!screenshotImg) return;
  ctx.drawImage(screenshotImg, 0, 0, cv.width, cv.height);
  const sx = cv.width / Number($("dev-w").value), sy = cv.height / Number($("dev-h").value);
  ctx.lineWidth = 2; ctx.font = "12px sans-serif";
  currentElements().forEach((e) => {
    ctx.strokeStyle = "#1f5fbf"; ctx.strokeRect(e.x * sx, e.y * sy, e.width * sx, e.height * sy);
    ctx.fillStyle = "#1f5fbf"; ctx.fillText(e.label || e.id || "", e.x * sx + 3, e.y * sy + 13);
  });
  if (drag) { ctx.strokeStyle = "#d92d20"; ctx.strokeRect(drag.x, drag.y, drag.w, drag.h); }
}

function setupAnnotator() {
  const cv = $("annot-canvas");
  let start = null;
  const pt = (ev) => { const r = cv.getBoundingClientRect(); return { x: (ev.clientX - r.left) * cv.width / r.width, y: (ev.clientY - r.top) * cv.height / r.height }; };
  cv.addEventListener("pointerdown", (ev) => { start = pt(ev); cv.setPointerCapture(ev.pointerId); });
  cv.addEventListener("pointermove", (ev) => {
    if (!start) return; const p = pt(ev);
    redrawAnnot({ x: Math.min(start.x, p.x), y: Math.min(start.y, p.y), w: Math.abs(p.x - start.x), h: Math.abs(p.y - start.y) });
  });
  cv.addEventListener("pointerup", (ev) => {
    if (!start) return;
    const p = pt(ev), sx = Number($("dev-w").value) / cv.width, sy = Number($("dev-h").value) / cv.height;
    const w = Math.abs(p.x - start.x) * sx, h = Math.abs(p.y - start.y) * sy;
    if (w > 10 && h > 10) {
      let cfg; try { cfg = JSON.parse($("json-input").value || "{}"); } catch (_) { cfg = {}; }
      if (Array.isArray(cfg)) cfg = { elements: cfg };
      cfg.elements = cfg.elements || [];
      const label = $("annot-label").value || "element";
      cfg.elements.push({ id: label.toLowerCase().replace(/[^a-z0-9]+/g, "_") + "_" + (cfg.elements.length + 1), label,
        type: $("annot-type").value, x: Math.round(Math.min(start.x, p.x) * sx), y: Math.round(Math.min(start.y, p.y) * sy),
        width: Math.round(w), height: Math.round(h) });
      $("json-input").value = JSON.stringify(cfg, null, 1);
    }
    start = null; redrawAnnot();
  });
  $("json-input").addEventListener("input", () => redrawAnnot());
}

function onFile(ev) {
  const file = ev.target.files[0];
  if (!file) { screenshotData = null; screenshotImg = null; $("annot").hidden = true; return; }
  const reader = new FileReader();
  reader.onload = () => {
    const img = new Image();
    img.onload = () => {
      // Keep upload requests below Flask's 12 MB limit and match the server's
      // own image-size cap. Coordinates are then based on the same image that
      // is sent to the analyzer and shown in the result.
      const scale = Math.min(1, 1200 / img.naturalWidth, 2600 / img.naturalHeight);
      const width = Math.max(1, Math.round(img.naturalWidth * scale));
      const height = Math.max(1, Math.round(img.naturalHeight * scale));
      let data = reader.result;
      if (width !== img.naturalWidth || height !== img.naturalHeight || data.length > 8 * 1024 * 1024) {
        const source = document.createElement("canvas");
        source.width = width; source.height = height;
        const sourceCtx = source.getContext("2d");
        sourceCtx.fillStyle = "#fff"; sourceCtx.fillRect(0, 0, width, height);
        sourceCtx.drawImage(img, 0, 0, width, height);
        data = source.toDataURL("image/jpeg", 0.88);
      }
      const normalized = new Image();
      normalized.onload = () => {
        screenshotData = data; screenshotImg = normalized;
        $("dev-w").value = width; $("dev-h").value = height;
        const cv = $("annot-canvas"); cv.width = 360; cv.height = Math.round(360 * height / width);
        $("annot").hidden = false; redrawAnnot();
        const resized = width !== img.naturalWidth || height !== img.naturalHeight;
        setStatus(`Screenshot loaded${resized ? " and resized for analysis" : ""}: device size set to ${width} × ${height}. Draw boxes or paste JSON.`);
      };
      normalized.onerror = () => setStatus("That screenshot could not be prepared for analysis.", true);
      normalized.src = data;
    };
    img.onerror = () => setStatus("That file could not be read as an image.", true);
    img.src = reader.result;
  };
  reader.readAsDataURL(file);
}

$("btn-analyze").addEventListener("click", analyze);
$("btn-pdf").addEventListener("click", () => exportAs("/api/report", "one_handed_report.pdf"));
$("btn-json").addEventListener("click", () => exportAs("/api/export", "one_handed_result.json"));
$("sample-select").addEventListener("change", (e) => loadSample(e.target.value));
$("file-input").addEventListener("change", onFile);
setupAnnotator();
loadSamples();
