"use strict";
/* Frontend for the photograph-to-painting simulator.
 * All image processing happens in the Python backend; this file only handles
 * UI state, validation, requests and display. Nothing here fabricates results:
 * the completed state is shown only after the backend returned a finished job
 * AND its PNG actually loaded in the browser. */

const $ = (id) => document.getElementById(id);
const PREP_KEYS = ["max_side", "bilateral", "edge_sensitivity", "n_clusters"];
const ALLOWED_EXT = [".jpg", ".jpeg", ".png"];
const ALLOWED_TYPES = ["image/jpeg", "image/png"];
const STYLE_LABELS = { impressionist: "Impressionist", oil: "Oil Painting", watercolor: "Watercolor" };
// The six algorithms listed in the "Algorithms used" panel. Status is derived
// from the current settings; "Last painting" comes from the backend's report of
// what actually ran (result.algorithms), never from these labels.
const ALGORITHMS = [
  {
    name: "Canny Edge Detection",
    what: "Finds the important outlines (object boundaries) in the photo.",
    where: "Edges preview; strokes stop at these edges",
    status: () => ["Active", "always runs"],
    used: (a) => a.canny_edge_detection,
  },
  {
    name: "K-means Clustering",
    what: "Groups similar pixel colours into K representative colour groups.",
    where: "Colours preview and palette strip",
    status: (s) => ["Active", s.use_palette ? "also picks the paint colours (limited palette on)" : "preview only; strokes use photo colours"],
    used: (a) => a.kmeans_clustering && a.kmeans_clustering.ran,
  },
  {
    name: "Multi-scale Brush Stroke Rendering",
    what: "Paints large strokes first, then smaller ones only where detail is still missing.",
    where: "The painting; Layers & timing table",
    status: () => ["Active", "every style"],
    used: (a) => a.multiscale_brush_strokes && a.multiscale_brush_strokes.layers > 0,
  },
  {
    name: "Watercolor Wash Simulation",
    what: "Translucent soft washes with dried edges, granulation and paper texture.",
    where: "The painting, with the Watercolor style",
    status: (s) => (s.style === "watercolor" ? ["Active", "Watercolor selected"] : ["Optional", "select the Watercolor style"]),
    used: (a) => a.watercolor_wash_simulation,
  },
  {
    name: "Bilateral Filtering",
    what: "Smooths noise and grain while keeping edges sharp.",
    where: "Prepared photo preview",
    status: (s) => (s.bilateral ? ["Active", "Reduce image noise is on"] : ["Optional", "off (Advanced → Reduce image noise)"]),
    used: (a) => a.bilateral_filtering,
  },
  {
    name: "Greedy Optimization",
    what: "Tries small edits to single strokes and keeps one only if the error objective goes down.",
    where: "Quality refinement card (objective before → after)",
    status: (s) => (s.opt_iterations > 0 ? ["Active", `${s.opt_iterations} passes`] : ["Optional", "off (Quality refinement = 0)"]),
    used: (a) => a.greedy_optimization && a.greedy_optimization.ran,
  },
];

function renderAlgorithms() {
  const body = $("algos-body");
  if (!body) return;
  const s = readSettings();
  const last = state.latest && state.latest.result ? state.latest.result.algorithms : null;
  body.replaceChildren(...ALGORITHMS.map((al) => {
    const tr = document.createElement("tr");
    const [status, note] = al.status(s);
    const cells = [al.name, al.what, al.where];
    const labels = ["Algorithm", "What it does", "Where to see it"];
    cells.forEach((t, i) => {
      const td = document.createElement("td");
      td.textContent = t;
      td.dataset.label = labels[i];
      if (i === 0) td.className = "algo-name";
      tr.appendChild(td);
    });
    const st = document.createElement("td");
    st.dataset.label = "Status";
    const badge = Object.assign(document.createElement("span"), { className: `status ${status.toLowerCase().replace(" ", "-")}`, textContent: status });
    st.append(badge, Object.assign(document.createElement("small"), { className: "status-note", textContent: note }));
    tr.appendChild(st);
    const lp = document.createElement("td");
    lp.dataset.label = "Last painting";
    lp.textContent = last ? (al.used(last) ? "✓ used" : "— not used") : "—";
    lp.className = last && al.used(last) ? "used" : "muted";
    tr.appendChild(lp);
    return tr;
  }));
}

// Settings a quality preset controls (visible ones move their sliders; the rest are hidden).
const PRESET_VISIBLE = ["max_side", "detail", "density", "opt_iterations"];
const TEXTURE_HINTS = {
  impressionist: "Canvas grain and a light raised-paint effect on the strokes.",
  oil: "Thickness of the paint: brush-hair grooves, raised impasto ridges, and how much each stroke's colour shifts along its length.",
  watercolor: "Paper grain, pigment settling in the paper's dips, and the slightly darker dried edge of each wash.",
};

const state = {
  config: null,
  imageId: null,
  objectUrl: null,
  uploading: false,
  previewSeq: 0,
  previewTimer: null,
  running: false,
  jobSeq: 0,
  elapsedTimer: null,
  latest: null, // { jobId, settings, result, downloadUrl }
  preset: "balanced", // or null when the user has customised preset-controlled settings
  hidden: { opt_candidates: 4, max_strokes: 40000, edge_weight: 1.0 }, // not shown in the UI
};

// ------------------------------------------------------------------ utils

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const show = (el, on = true) => { el.hidden = !on; };

function fixed(v, d = 2) {
  return v === null || v === undefined || Number.isNaN(v) ? "n/a" : Number(v).toFixed(d);
}

async function api(path, opts = {}) {
  let res;
  try {
    res = await fetch(path, opts);
  } catch {
    throw new Error("Cannot reach the backend. Is the server running?");
  }
  const ct = res.headers.get("content-type") || "";
  const body = ct.includes("application/json") ? await res.json().catch(() => null) : null;
  if (!res.ok) {
    let msg = body && body.detail;
    if (Array.isArray(msg)) msg = msg.map((d) => `${(d.loc || []).slice(1).join(".") || "request"}: ${d.msg}`).join("; ");
    const err = new Error(msg || `Request failed (HTTP ${res.status}).`);
    err.status = res.status;
    throw err;
  }
  return body;
}

function loadImage(img, src) {
  return new Promise((resolve, reject) => {
    img.onload = () => (img.naturalWidth > 0 ? resolve() : reject(new Error("The returned image is empty.")));
    img.onerror = () => reject(new Error("The painting image could not be loaded."));
    img.src = src;
  });
}

function setAlert(el, msg) {
  el.textContent = msg || "";
  show(el, Boolean(msg));
}

// ------------------------------------------------------------------ settings

const FORMAT = {
  max_side: (v) => `${v}px`,
  n_clusters: (v) => String(v),
  opt_iterations: (v) => String(v),
  opt_candidates: (v) => String(v),
  max_strokes: (v) => Number(v).toLocaleString(),
  edge_weight: (v) => Number(v).toFixed(1),
};

function updateOutputs() {
  document.querySelectorAll("#settings .field").forEach((f) => {
    const input = f.querySelector("input[type=range]");
    const out = f.querySelector("output");
    if (input && out) out.textContent = (FORMAT[input.name] || ((v) => Number(v).toFixed(2)))(input.value);
  });
  const style = currentStyle();
  const isWater = style === "watercolor";
  $("outlines").disabled = !isWater;
  show($("outlines-row"), isWater);
  $("texture-hint").textContent = TEXTURE_HINTS[style];
  appendRangeInfo($("texture-hint"), "texture");
  $("n_clusters").disabled = false;
  $("n_clusters").closest(".field").classList.toggle("dimmed", !$("use_palette").checked);
  $("seed").disabled = !$("fixed_seed").checked;
  renderAlgorithms();
}

function appendRangeInfo(el, name) {
  const input = $(name);
  const d = state.config && state.config.defaults ? state.config.defaults[name] : null;
  if (!input || d === null || d === undefined) return;
  const fmt = FORMAT[name] || ((v) => String(v));
  const span = document.createElement("span");
  span.className = "range-info";
  span.textContent = ` Range ${fmt(input.min)}–${fmt(input.max)}, default ${fmt(d)}.`;
  el.appendChild(span);
}

function fillRangeInfo() {
  document.querySelectorAll("span.range-info[data-for]").forEach((sp) => {
    const name = sp.dataset.for;
    const input = $(name);
    const d = state.config.defaults[name];
    const fmt = FORMAT[name] || ((v) => String(v));
    sp.textContent = ` Range ${fmt(input.min)}–${fmt(input.max)}, default ${fmt(d)}.`;
  });
}

function presetInfo(key) {
  const p = state.config && state.config.presets ? state.config.presets[key] : null;
  if (!p) return;
  let text = p.description;
  if (p.typical_seconds) text += ` Typically ${p.typical_seconds} per painting on a laptop CPU.`;
  $("preset-desc").textContent = text;
  const warn = $("preset-warn");
  warn.textContent = key === "high" ? "High Quality can take noticeably longer, especially for portraits and busy photos." : "";
  show(warn, key === "high");
}

function applyPreset(key) {
  const p = state.config.presets[key];
  if (!p) return;
  for (const [k, v] of Object.entries(p.settings)) {
    if (PRESET_VISIBLE.includes(k)) $(k).value = v;
    else state.hidden[k] = v;
  }
  state.preset = key;
  const r = document.querySelector(`input[name=preset][value="${key}"]`);
  if (r) r.checked = true;
  presetInfo(key);
  updateOutputs();
}

function checkCustom() {
  // If a preset-controlled slider no longer matches the active preset, mark settings as custom.
  if (!state.preset) return;
  const p = state.config.presets[state.preset].settings;
  const differs = PRESET_VISIBLE.some((k) => Number($(k).value) !== Number(p[k]));
  if (differs) {
    const base = state.config.presets[state.preset].label;
    document.querySelectorAll("input[name=preset]").forEach((r) => (r.checked = false));
    $("preset-desc").textContent = `Custom settings (started from ${base}).`;
    show($("preset-warn"), false);
    state.preset = null;
  }
}

function currentStyle() {
  const el = document.querySelector("input[name=style]:checked");
  return el ? el.value : "impressionist";
}

function readSettings() {
  const num = (id) => Number($(id).value);
  const style = currentStyle();
  return {
    max_side: num("max_side"),
    bilateral: $("bilateral").checked,
    edge_sensitivity: num("edge_sensitivity"),
    n_clusters: num("n_clusters"),
    style,
    stroke_scale: num("stroke_scale"),
    detail: num("detail"),
    density: num("density"),
    texture: num("texture"),
    edge_awareness: num("edge_awareness"),
    randomness: num("randomness"),
    use_palette: $("use_palette").checked,
    outlines: style === "watercolor" && $("outlines").checked,
    seed: $("fixed_seed").checked ? Math.max(0, Math.floor(num("seed") || 0)) : null,
    max_strokes: state.hidden.max_strokes,
    opt_iterations: num("opt_iterations"),
    opt_candidates: state.hidden.opt_candidates,
    edge_weight: state.hidden.edge_weight,
  };
}

function applyDefaults(d) {
  for (const [k, v] of Object.entries(d)) {
    const el = $(k);
    if (k in state.hidden) { state.hidden[k] = v; continue; }
    if (!el) {
      if (k === "style") {
        const r = document.querySelector(`input[name=style][value="${v}"]`);
        if (r) r.checked = true;
      }
      continue;
    }
    if (el.type === "checkbox") el.checked = Boolean(v);
    else if (k === "seed") { $("fixed_seed").checked = v !== null; el.value = v ?? 42; }
    else el.value = v;
  }
  updateOutputs();
}

const sameSettings = (a, b) => JSON.stringify(a) === JSON.stringify(b);

function updateStale() {
  const stale = Boolean(state.latest) && !sameSettings(readSettings(), state.latest.settings);
  show($("stale-badge"), stale && !state.running);
  updateGenerateState();
  renderAlgorithms();
}

function updateGenerateState() {
  const btn = $("generate");
  const ready = Boolean(state.imageId) && !state.uploading;
  btn.disabled = !ready || state.running;
  btn.setAttribute("aria-busy", String(state.running));
  if (state.running) btn.textContent = "Generating…";
  else btn.textContent = state.latest ? "Regenerate painting" : "Generate painting";
  const hint = $("generate-hint");
  if (!state.imageId) hint.textContent = "Upload a photograph first.";
  else if (state.running) hint.textContent = "Processing on the CPU — please wait.";
  else if (state.latest && !sameSettings(readSettings(), state.latest.settings)) hint.textContent = "Settings changed since the last painting.";
  else hint.textContent = state.latest ? "Showing the latest painting for these settings." : "Ready.";
}

// ------------------------------------------------------------------ upload

function validateFile(file) {
  if (!file) return "No file selected.";
  const name = file.name.toLowerCase();
  if (!ALLOWED_EXT.some((e) => name.endsWith(e))) return `Unsupported file type "${file.name}". Please choose a JPG or PNG image.`;
  if (file.type && !ALLOWED_TYPES.includes(file.type)) return `Unsupported file type (${file.type}). Please choose a JPG or PNG image.`;
  if (file.size === 0) return "The file is empty.";
  const maxMb = state.config ? state.config.max_upload_mb : 30;
  if (file.size > maxMb * 1024 * 1024) return `File is too large (${(file.size / 1048576).toFixed(1)} MB). The limit is ${maxMb} MB.`;
  return null;
}

async function handleFile(file) {
  setAlert($("upload-error"), "");
  if (state.running) { setAlert($("upload-error"), "Please wait for the current painting to finish before replacing the image."); return; }
  const problem = validateFile(file);
  if (problem) { setAlert($("upload-error"), problem); return; }

  state.uploading = true;
  updateGenerateState();
  const dz = $("dropzone");
  show(dz.querySelector(".dz-empty"), false);
  show(dz.querySelector(".dz-file"), false);
  show(dz.querySelector(".dz-busy"), true);
  try {
    const fd = new FormData();
    fd.append("file", file, file.name);
    const r = await api("/api/images", { method: "POST", body: fd });
    state.imageId = r.image_id;
    if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
    state.objectUrl = URL.createObjectURL(file);
    $("pv-original").src = state.objectUrl;
    $("file-name").textContent = r.filename;
    $("file-meta").textContent = `${r.width} × ${r.height} px · ${(file.size / 1048576).toFixed(2)} MB`;
    dz.classList.add("has-file");
    // A new image invalidates any previous painting.
    state.latest = null;
    state.jobSeq++;
    show($("result"), false);
    show($("output"), false);
    setAlert($("job-error"), "");
    show($("previews"), true);
    requestPreview(true);
  } catch (e) {
    setAlert($("upload-error"), e.message);
  } finally {
    state.uploading = false;
    show(dz.querySelector(".dz-busy"), false);
    show(dz.querySelector(state.imageId ? ".dz-file" : ".dz-empty"), true);
    updateGenerateState();
    updateStale();
  }
}

// ------------------------------------------------------------------ preview

function requestPreview(immediate = false) {
  if (!state.imageId) return;
  clearTimeout(state.previewTimer);
  state.previewTimer = setTimeout(runPreview, immediate ? 0 : 350);
}

async function runPreview() {
  const seq = ++state.previewSeq;
  const s = readSettings();
  const body = { image_id: state.imageId };
  PREP_KEYS.forEach((k) => (body[k] = s[k]));
  setAlert($("preview-error"), "");
  $("preview-status").textContent = "Analysing…";
  ["pv-pre", "pv-edges", "pv-seg"].forEach((id) => $(id).parentElement.classList.add("loading"));
  try {
    const r = await api("/api/preview", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (seq !== state.previewSeq) return; // a newer request superseded this one
    $("pv-pre").src = r.preprocessed;
    $("pv-edges").src = r.edges;
    $("pv-seg").src = r.segmentation;
    $("cap-pre").textContent = `Prepared photo (${r.width}×${r.height})`;
    $("algo-pre").textContent = r.bilateral_applied ? "[Preprocessing / Bilateral Filtering]" : "[Preprocessing]";
    $("cap-edges").textContent = `Edges (${(100 * r.edge_fraction).toFixed(1)}% of pixels)`;
    $("cap-seg").textContent = `Colours (${r.palette.length} groups)`;
    const pal = $("palette");
    pal.replaceChildren(...r.palette.map((c) => {
      const sp = document.createElement("span");
      sp.style.background = `rgb(${c[0]},${c[1]},${c[2]})`;
      sp.title = `rgb(${c.join(", ")})`;
      return sp;
    }));
    $("preview-status").textContent = "";
  } catch (e) {
    if (seq !== state.previewSeq) return;
    $("preview-status").textContent = "";
    setAlert($("preview-error"), `Preview failed: ${e.message}`);
  } finally {
    if (seq === state.previewSeq) ["pv-pre", "pv-edges", "pv-seg"].forEach((id) => $(id).parentElement.classList.remove("loading"));
  }
}

// ------------------------------------------------------------------ generation

function startElapsed() {
  const t0 = performance.now();
  clearInterval(state.elapsedTimer);
  state.elapsedTimer = setInterval(() => { $("progress-elapsed").textContent = `${((performance.now() - t0) / 1000).toFixed(1)} s`; }, 200);
}

function setProgress(stage, frac) {
  $("progress-stage").textContent = stage;
  $("progress-bar").style.width = `${Math.round(Math.max(0, Math.min(1, frac)) * 100)}%`;
}

async function pollJob(jobId, seq) {
  for (;;) {
    const j = await api(`/api/jobs/${jobId}`);
    if (seq !== state.jobSeq) throw Object.assign(new Error("superseded"), { superseded: true });
    setProgress(j.stage, j.progress);
    if (j.status === "done") return j;
    if (j.status === "error") throw new Error(j.error || "Painting failed.");
    await sleep(400);
  }
}

async function generate() {
  if (state.running || !state.imageId || state.uploading) return; // duplicate-request guard
  const settings = readSettings();
  const seq = ++state.jobSeq;
  state.running = true;
  updateGenerateState();
  show($("result"), true);
  show($("output"), false); // never leave an older painting on screen while a new one is computed
  show($("stale-badge"), false);
  setAlert($("job-error"), "");
  setProgress("Submitting…", 0);
  $("progress-elapsed").textContent = "";
  show($("progress"), true);
  startElapsed();
  try {
    const job = await api("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_id: state.imageId, ...settings }),
    });
    const done = await pollJob(job.job_id, seq);
    await Promise.all([loadImage($("cmp-after"), done.image_url), loadImage($("cmp-before"), done.target_url)]);
    if (seq !== state.jobSeq) return;
    state.latest = { jobId: done.job_id, settings, result: done.result, downloadUrl: done.download_url };
    renderResult(done);
    show($("output"), true);
  } catch (e) {
    if (e.superseded || seq !== state.jobSeq) return;
    if (e.status === 404 && /Image not found/.test(e.message)) {
      state.imageId = null;
      e.message += " (The server keeps only recent uploads in memory.)";
    }
    state.latest = null;
    setAlert($("job-error"), e.message);
  } finally {
    if (seq === state.jobSeq) {
      state.running = false;
      clearInterval(state.elapsedTimer);
      show($("progress"), false);
      updateGenerateState();
      updateStale();
    }
  }
}

function renderResult(job) {
  const r = job.result;
  const m = r.metrics;
  $("ck-edge").textContent = m.edge_f1 === null ? "" : `(Edge F1 ${fixed(m.edge_f1, 2)})`;
  $("ck-time").textContent = `(${fixed(r.processing_seconds, 1)} s)`;
  document.querySelectorAll("#checklist input").forEach((c) => (c.checked = false));
  $("m-mse").textContent = fixed(m.mse, 1);
  $("m-psnr").textContent = m.psnr === null ? "∞" : `${fixed(m.psnr, 2)} dB`;
  $("m-ssim").textContent = fixed(m.ssim, 3);
  $("m-edge").textContent = fixed(m.edge_f1, 3);
  $("m-edge").title = m.edge_f1 === null ? "Undefined: the photo has no edges at the evaluation thresholds."
    : `precision ${fixed(m.edge_precision, 3)} · recall ${fixed(m.edge_recall, 3)}`;
  $("m-strokes").textContent = r.n_strokes.toLocaleString();
  $("m-time").textContent = `${fixed(r.processing_seconds, 2)} s`;
  const s = job.settings;
  $("output-meta").textContent = `${r.width}×${r.height}px · ${STYLE_LABELS[s.style]} · ${s.seed === null ? "random seed" : `seed ${s.seed}`}`;
  $("download").href = job.download_url;

  const w = $("warnings");
  w.replaceChildren(...(r.warnings || []).map((t) => Object.assign(document.createElement("div"), { textContent: t })));
  show(w, (r.warnings || []).length > 0);

  const o = r.optimization;
  const chart = $("opt-chart");
  chart.replaceChildren();
  if (!o) {
    $("opt-text").textContent = "Off (0 passes).";
  } else {
    $("opt-text").textContent =
      `${o.iterations} passes kept ${o.accepted} small stroke edits (${o.candidates_evaluated} tried) in ${o.seconds.toFixed(1)} s. ` +
      `Difference from the photo (edge-weighted MSE) went ${o.error_before.toFixed(5)} → ${o.error_after.toFixed(5)} ` +
      `(${o.improvement_pct.toFixed(2)}% lower). Edits are kept only if they lower this number — closer to the photo, not necessarily a nicer painting.`;
    drawChart(chart, o.history);
  }

  const tb = $("layers-table").querySelector("tbody");
  tb.replaceChildren(...r.layers.map((l, i) => {
    const tr = document.createElement("tr");
    [`${i + 1}${l.passes > 1 ? ` (×${l.passes})` : ""}`, `${l.width.toFixed(1)} px`, l.strokes.toLocaleString(), `${l.mean_length.toFixed(1)} px`]
      .forEach((t) => tr.appendChild(Object.assign(document.createElement("td"), { textContent: t })));
    return tr;
  }));
  $("timings").replaceChildren(...Object.entries(r.timings).map(([k, v]) =>
    Object.assign(document.createElement("li"), { textContent: `${k}: ${v.toFixed(2)} s` })));
  setCompare(50);
  renderAlgorithms();
}

function drawChart(svg, hist) {
  if (!hist || hist.length < 2) return;
  const W = 300, H = 90, pad = 6;
  const lo = Math.min(...hist), hi = Math.max(...hist);
  const span = hi - lo || 1;
  const pts = hist.map((v, i) => `${(pad + (i / (hist.length - 1)) * (W - 2 * pad)).toFixed(1)},${(pad + (1 - (v - lo) / span) * (H - 2 * pad)).toFixed(1)}`);
  const ns = "http://www.w3.org/2000/svg";
  const line = document.createElementNS(ns, "polyline");
  line.setAttribute("points", pts.join(" "));
  line.setAttribute("fill", "none");
  line.setAttribute("stroke", "var(--accent)");
  line.setAttribute("stroke-width", "1.6");
  line.setAttribute("vector-effect", "non-scaling-stroke");
  svg.appendChild(line);
}

function setCompare(v) {
  $("cmp-range").value = v;
  $("cmp-before-wrap").style.clipPath = `inset(0 ${100 - v}% 0 0)`;
  $("cmp-handle").style.left = `${v}%`;
}

// ------------------------------------------------------------------ wiring

function wire() {
  const dz = $("dropzone");
  const input = $("file-input");
  const openPicker = () => { if (!state.uploading) input.click(); };
  $("browse").addEventListener("click", (e) => { e.stopPropagation(); openPicker(); });
  $("replace").addEventListener("click", (e) => { e.stopPropagation(); openPicker(); });
  dz.addEventListener("click", () => { if (!state.imageId) openPicker(); });
  dz.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openPicker(); } });
  input.addEventListener("change", () => { if (input.files[0]) handleFile(input.files[0]); input.value = ""; });
  ["dragenter", "dragover"].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.add("dragover"); }));
  ["dragleave", "drop"].forEach((t) => dz.addEventListener(t, () => dz.classList.remove("dragover")));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    const files = e.dataTransfer && e.dataTransfer.files;
    if (!files || files.length === 0) return;
    if (files.length > 1) { setAlert($("upload-error"), "Please drop a single image."); return; }
    handleFile(files[0]);
  });
  // Dropping a file elsewhere must not navigate away from the app.
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => e.preventDefault());

  const form = $("settings");
  document.querySelectorAll("input[name=preset]").forEach((r) =>
    r.addEventListener("change", (e) => {
      e.stopPropagation();
      applyPreset(r.value);
      requestPreview();
      updateStale();
    }));
  form.addEventListener("input", (e) => {
    if (e.target.name === "preset") return;
    if (PRESET_VISIBLE.includes(e.target.name)) checkCustom();
    updateOutputs();
    if (PREP_KEYS.includes(e.target.name)) requestPreview();
    updateStale();
  });
  form.addEventListener("change", (e) => {
    if (e.target.name === "preset") return;
    updateOutputs();
    if (PREP_KEYS.includes(e.target.name)) requestPreview();
    updateStale();
  });
  $("fixed_seed").addEventListener("change", () => { updateOutputs(); updateStale(); });
  $("generate").addEventListener("click", generate);
  $("cmp-range").addEventListener("input", (e) => setCompare(Number(e.target.value)));
}

async function init() {
  wire();
  try {
    state.config = await api("/api/config");
    $("max-mb").textContent = state.config.max_upload_mb;
    applyDefaults(state.config.defaults);
    fillRangeInfo();
    applyPreset(state.config.default_preset || "balanced");
  } catch (e) {
    setAlert($("upload-error"), `Could not load settings from the backend: ${e.message}`);
    updateOutputs();
  }
  updateGenerateState();
}

init();
