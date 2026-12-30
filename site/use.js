"use strict";

const $ = (id) => document.getElementById(id);
const canvas = $("map");
const ctx = canvas.getContext("2d");
const identity = () => [[[1, 0], [0, 1]], [[1, 0], [0, 1]]];
const clone = (x) => JSON.parse(JSON.stringify(x));
const defaultGuides = () => ({
  enabled: false, families: [["100", "111"], ["100", "111"]], label: "plane", anchor: [0, 0],
});
const state = {
  guides: defaultGuides(),
  lattice: "FCC", axis: "110", angle: 38.94244126898139,
  // Grain 2 repeats grain 1 while these are null (a homophase bicrystal).
  lattice2: null, axis2: null, ratio: 1,
  displayRotation: 0, a0: 3.52,
  center: [0, 0], scale: 1, width: 12, height: 9,
  visibleLayers: [new Set([0, 1]), new Set([0, 1])],
  colors: ["#1677d2", "#e35d35"], symbols: ["o", "d"], sizes: [1, 1],
  mode: "idle", boundary: [], gbMaxIndex: 12, atoms: [], axialRepeat: 0,
  gbMaxLength: 150, gbTolerance: .1,
  regions: [true, true, true, true], referenceAxes: true,
  nearEnabled: false, nearCell: null,
  deformations: identity(), translations: [[0, 0], [0, 0]],
  grainDisplacements: [[], []], translationCorners: [],
  manual: [], manualLocalCutoff: null, manualFit: null, manualOriginal: null,
  showCell: false, cleanPNG: false,
};
let metadata;
let pattern;
let worker;
let workerFailure;
let retryInFlight = false;
let callNumber = 0;
const awaiting = new Map();
let renderGeneration = 0;
let analysisGeneration = 0;
let geometryGeneration = 0;
const analysisRequests = new Map();
let gbPreview, gbIndex, gbPeriod;
const experiments = [];
let vectorReading;
let vectorPending;
let renderTimer;
let drawFrame;
let canvasMetrics;
let transformCache;
let visibilityCache;
let visibleRevision = 0;
let gpuRenderer;
let renderCoverage;
let renderPending;
let renderError;
let angleSliderDragging = false;
let angleDragFinished;
let anglePreview;
let pointerStart;
let dragDistance = 0;
const activePointers = new Map();
let pinchStart;
let gestureWasPinch = false;
let gestureNeedsRender = false;
// A rectangle edits one fixed source selection, never atoms entering its
// destination. These UI snapshots do not change the portable delta history.
let translationSelection = null;
let translationPreview = null;
let translationPointer;
let translationVector = null;
let translationUndo = [[], []];

if (window.matchMedia("(max-width: 820px)").matches) {
  state.referenceAxes = false;
  $("reference-axes").checked = false;
  $("plot-legend-panel").open = false;
}

function setStatus(message) {
  const displayed = currentPattern() ? visibleData() : previewVisibleData();
  const g1 = displayed?.atoms[0].count || 0;
  const g2 = displayed?.atoms[1].count || 0;
  const cslPoints = pattern ? visibleCSL() : [];
  const layerCounts = currentPattern() ? visibleData().layerCounts : new Map();
  const byLayer = Array.from(layerCounts, ([layer, count]) => `${layer < 26 ? String.fromCharCode(65 + layer) : `L${layer + 1}`}: ${count}`).join(", ");
  const edgeHint = !currentPattern() && displayed && !displayed.coverageComplete
    ? `<br>${angleSliderDragging ? "Release to update edge atoms." : "Updating edge atoms…"}` : "";
  const cslName = metadata && !metadata.homophase ? "Coincident columns" : "Same-layer CSL";
  setHTML($("status"), `<strong>${escapeHtml(message)}</strong>Drag to pan · pinch or wheel to zoom<br>Visible G1 / G2: ${g1} / ${g2}<br>${cslName}: ${currentPattern() ? cslPoints.length : "updating"}${byLayer ? ` · ${escapeHtml(byLayer)}` : ""}${edgeHint}<br>Compute: on this device`);
}
function setHTML(element, html) {
  if (element.innerHTML !== html) element.innerHTML = html;
}
function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
}
function request(action, data = {}) {
  if (workerFailure) return Promise.reject(workerFailure);
  return new Promise((resolve, reject) => {
    const id = ++callNumber;
    awaiting.set(id, {resolve, reject});
    postToWorker({id, request: {action, ...data}});
  });
}
function startWorker() {
  const owner = new Worker("./use_worker.js", {type:"module"});
  worker = owner; workerFailure = undefined;
  owner.onmessage = ({data}) => {
  if (owner !== worker) return;
  if (data.type === "ready") { setStatus("Ready · choose an interaction tool"); return; }
  const item = awaiting.get(data.id);
  if (!item) return;
  awaiting.delete(data.id);
  if (data.type === "error") {
    const error = new Error(data.message);
    error.name = data.name || "Error";
    item.reject(error);
  }
  else item.resolve(data.result);
};
  owner.onerror = () => {
    if (owner === worker) retireWorker(new Error("The local engine stopped. Check your connection and retry."));
  };
  owner.onmessageerror = () => {
    if (owner === worker) retireWorker(new Error("The local engine returned an unreadable response. Retry the engine."));
  };
}
function postToWorker(message) {
  if (workerFailure) return false;
  try { worker.postMessage(message); return true; }
  catch (error) { retireWorker(error); return false; }
}
function retireWorker(error) {
  releaseAngleDrag();
  workerFailure = error;
  gbIndex = null; clearBoundaryPreview();
  updatePeriodicity();
  worker?.terminate();
  renderGeneration++; geometryGeneration++;
  invalidateAnalyses();
  clearTimeout(renderTimer);
  renderError = error; renderPending?.finish();
  const pending = [...awaiting.values()]; awaiting.clear();
  pending.forEach(item => item.reject(error));
  fail(error);
}
async function retryEngine() {
  if (retryInFlight) return;
  retryInFlight = true;
  try {
    retireWorker(new Error("Restarting the local engine…"));
    startWorker();
    $("retry-engine").hidden = true;
    $("engine-overlay").querySelector("strong").textContent = "Restarting DichromaticMap";
    $("engine-overlay").querySelector("span").textContent = "Loading Python + NumPy on your device…";
    $("engine-overlay").querySelector(".engine-spinner").classList.remove("hidden");
    renderCoverage = undefined;
    await loadMetadata(false);
    if (state.atoms.length === 2) updateVector();
    if (state.manual.length === 4) countManual();
  } catch (error) { retireWorker(error); }
  finally { retryInFlight = false; }
}
function fail(error) {
  if (error.name === "AbortError") return;
  const message = error.message || String(error);
  setStatus(message);
  if (!pattern || workerFailure) {
    $("engine-overlay").classList.remove("hidden");
    $("engine-overlay").querySelector("strong").textContent = "Unable to start the online app";
    $("engine-overlay").querySelector("span").textContent = message;
    $("engine-overlay").querySelector(".engine-spinner").classList.add("hidden");
    $("retry-engine").hidden = false;
  }
}
try { startWorker(); } catch (error) { retireWorker(error); }

function viewSize(metrics = refreshCanvasMetrics()) {
  const {width: drawW, height: drawH} = metrics.plot;
  state.width = 12 * state.scale;
  state.height = state.width * drawH / drawW;
}
function renderDimensions(viewWidth = state.width, viewHeight = state.height, rotation = state.displayRotation) {
  // The lattice engine crops in unrotated coordinates. Cover every corner of
  // the displayed rectangle after rotating it back into those coordinates.
  const radians = rotation * Math.PI / 180;
  const cosine = Math.abs(Math.cos(radians));
  const sine = Math.abs(Math.sin(radians));
  const dimensions = {
    width: Math.max(viewWidth * 1.43, cosine * viewWidth + sine * viewHeight + 2),
    height: Math.max(viewHeight * 1.43, sine * viewWidth + cosine * viewHeight + 2),
  };
  // Cover centered angle previews through any rotation when the extra buffer
  // is small. Keep wide or distant views bounded instead of allocating a huge
  // origin-centered circle just for a transient preview.
  const diagonal = Math.hypot(viewWidth, viewHeight) + .5;
  const width = Math.max(dimensions.width, diagonal), height = Math.max(dimensions.height, diagonal);
  if (width <= 150 && height <= 150 && width * height <= dimensions.width * dimensions.height * 1.25)
    return {width, height};
  return dimensions;
}
function rotate(point, degrees) {
  const a = degrees * Math.PI / 180, c = Math.cos(a), s = Math.sin(a);
  return [c * point[0] - s * point[1], s * point[0] + c * point[1]];
}
function plotRect() {
  return (canvasMetrics || refreshCanvasMetrics()).plot;
}
function refreshCanvasMetrics() {
  const rect = canvas.getBoundingClientRect();
  if (!canvasMetrics || canvasMetrics.width !== rect.width || canvasMetrics.height !== rect.height) {
    canvasMetrics = {width: rect.width, height: rect.height,
      plot: {left: 35, top: 30, width: Math.max(100, rect.width - 63),
             height: Math.max(100, rect.height - 66)}};
  }
  return canvasMetrics;
}
function viewTransform() {
  const r = plotRect();
  if (!transformCache || transformCache.rect !== r ||
      transformCache.cx !== state.center[0] || transformCache.cy !== state.center[1] ||
      transformCache.width !== state.width || transformCache.height !== state.height ||
      transformCache.rotation !== state.displayRotation) {
    const radians = state.displayRotation * Math.PI / 180;
    transformCache = {rect: r, cx: state.center[0], cy: state.center[1],
      width: state.width, height: state.height, rotation: state.displayRotation,
      cosine: Math.cos(radians), sine: Math.sin(radians),
      ox: r.left + r.width / 2, oy: r.top + r.height / 2};
  }
  return transformCache;
}
function screen(point) {
  const t = viewTransform();
  return [t.ox + (t.cosine * point[0] - t.sine * point[1] - t.cx) * t.rect.width / t.width,
          t.oy - (t.sine * point[0] + t.cosine * point[1] - t.cy) * t.rect.height / t.height];
}
function modelFromScreen(x, y) {
  const r = plotRect();
  const displayed = [state.center[0] + (x - r.left - r.width / 2) * state.width / r.width,
                     state.center[1] - (y - r.top - r.height / 2) * state.height / r.height];
  return rotate(displayed, -state.displayRotation);
}
function inView(point) {
  const [x, y] = screen(point), r = plotRect();
  return x >= r.left && x <= r.left + r.width && y >= r.top && y <= r.top + r.height;
}
function sideVisible(point, grain) {
  return sideVisibleXY(point[0], point[1], grain);
}
function sideVisibleXY(x, y, grain) {
  if (state.boundary.length !== 2) return true;
  const [a, b] = state.boundary;
  const cross = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
  return (state.regions[2 * grain] && cross >= -1e-9) ||
         (state.regions[2 * grain + 1] && cross <= 1e-9);
}
function visiblePoints(grain) {
  return currentPattern() ? visibleData().points[grain] : [];
}
function visibleCSL() {
  return currentPattern() ? visibleData().csl : [];
}
function visibleLocal() {
  return currentPattern() ? visibleData().local : [];
}
function crystalParameters() {
  // Grain 2 fields are sent only when they differ, keeping homophase requests unchanged.
  const crystal = {lattice: state.lattice, axis: state.axis};
  if (state.lattice2 !== null) crystal.lattice2 = state.lattice2;
  if (state.axis2 !== null) crystal.axis2 = state.axis2;
  if (state.ratio !== 1) crystal.ratio = state.ratio;
  return crystal;
}
function sameCrystal(parameters) {
  const current = crystalParameters();
  return ["lattice", "axis", "lattice2", "axis2", "ratio"].every(key => parameters[key] === current[key]);
}
function localMatchingActive() {
  return state.nearEnabled && !state.nearCell && !state.manualFit;
}
function currentRenderParameters() {
  return {
    ...crystalParameters(), angle: state.angle,
    deformations: state.deformations, translations: state.translations,
    grain_displacements: state.grainDisplacements,
    local_matching: localMatchingActive(),
    local_distance: Number($("local-distance").value),
  };
}
function currentPattern() {
  return !angleSliderDragging && !!pattern && renderCoverage?.signature === JSON.stringify(currentRenderParameters());
}
async function waitForCurrentRender() {
  for (;;) {
    if (angleSliderDragging) { await angleDragFinished.promise; continue; }
    viewSize();
    if (currentPattern() && coveredView(renderCoverage)) return;
    if (!renderPending || renderPending.settled) renderRequest();
    const pending = renderPending;
    await pending.promise;
    if (pending !== renderPending) continue;
    if (renderError) throw renderError;
  }
}

// Angle previews only feed drawing. The committed Float64 rows, identities,
// matching results and currentPattern guard remain the scientific source.
function prepareAnglePreview() {
  if (anglePreview?.source === pattern && sameCrystal(anglePreview.parameters)) return;
  anglePreview = undefined;
  if (!pattern || !renderCoverage) return;
  const parameters = JSON.parse(renderCoverage.signature);
  // A piecewise move cannot be undone by the uniform preview transform.
  // Wait for exact new geometry when an angle change clears manual moves.
  if (parameters.grain_displacements?.some(operations => operations.length)) return;
  if (!sameCrystal(parameters)) return;
  const inverse = parameters.deformations.map(f => {
    const det = f[0][0] * f[1][1] - f[0][1] * f[1][0];
    return [f[1][1] / det, -f[0][1] / det, -f[1][0] / det, f[0][0] / det];
  });
  if (!inverse.flat().every(Number.isFinite)) return;
  const atoms = pattern.grains.map(source => {
    const rows = window.DichromaticRenderData.DenseRows.from(source, 6);
    return {rows, indices: new Uint32Array(rows.length), x: new Float64Array(rows.length),
      y: new Float64Array(rows.length), count: 0, layers: new Set()};
  });
  anglePreview = {source: pattern, parameters, inverse, atoms, angle: pattern.angle ?? parameters.angle,
    coverage: {center: [...renderCoverage.center], width: renderCoverage.width, height: renderCoverage.height},
    cslMarkers: {count: 0}, localMarkers: {count: 0}};
}
function previewVisibleData() {
  const preview = anglePreview;
  if (!preview || preview.source !== pattern || !sameCrystal(preview.parameters) ||
      preview.signature !== JSON.stringify(currentRenderParameters())) return null;
  const transform = viewTransform();
  const selection = `${[...state.visibleLayers[0]]}|${[...state.visibleLayers[1]]}|${state.boundary.flat()}|${state.regions}`;
  if (preview.drawnSignature === preview.signature && preview.transform === transform &&
      preview.selection === selection) return preview;
  preview.drawnSignature = preview.signature; preview.transform = transform; preview.selection = selection;
  preview.revision = ++visibleRevision;
  preview.coverageComplete = true;
  preview.reference_axes = [];
  preview.guides = [];
  const {cosine, sine, cx, cy, ox, oy, width, height, rect: r} = transform;
  for (let grain = 0; grain < 2; grain++) {
    const radians = (1 - 2 * grain) * (state.angle - preview.angle) * Math.PI / 360;
    const c = Math.cos(radians), s = Math.sin(radians), inv = preview.inverse[grain];
    const f = state.deformations[grain], oldShift = preview.parameters.translations[grain];
    const shift = state.translations[grain];
    // p = F R q + t. Undo the committed F/t before applying the new rotation
    // and current F/t; angle changes also reset a previously fitted structure.
    const b00 = c * inv[0] - s * inv[2], b01 = c * inv[1] - s * inv[3];
    const b10 = s * inv[0] + c * inv[2], b11 = s * inv[1] + c * inv[3];
    const a00 = f[0][0] * b00 + f[0][1] * b10, a01 = f[0][0] * b01 + f[0][1] * b11;
    const a10 = f[1][0] * b00 + f[1][1] * b10, a11 = f[1][0] * b01 + f[1][1] * b11;
    // The line direction follows the atoms' linear map, with no translation.
    for (const guide of preview.source.guides || []) {
      if (guide.grain !== grain) continue;
      const [x, y] = guide.vector;
      preview.guides.push({...guide, vector: [a00*x + a01*y, a10*x + a11*y]});
    }
    const det = a00 * a11 - a01 * a10, coverage = preview.coverage;
    for (const dx of [-width / 2, width / 2]) for (const dy of [-height / 2, height / 2]) {
      const mx = cosine * (cx + dx) + sine * (cy + dy) - shift[0];
      const my = -sine * (cx + dx) + cosine * (cy + dy) - shift[1];
      const oldX = (a11 * mx - a01 * my) / det + oldShift[0];
      const oldY = (-a10 * mx + a00 * my) / det + oldShift[1];
      if (!(Math.abs(oldX - coverage.center[0]) <= coverage.width / 2 &&
            Math.abs(oldY - coverage.center[1]) <= coverage.height / 2)) preview.coverageComplete = false;
    }
    const record = preview.atoms[grain], flat = record.rows.flat;
    record.count = 0; record.layers.clear();
    // The original spatial index uses old coordinates. Scan its immutable
    // rows and clip the transformed points, without rebuilding an index/frame.
    for (let index = 0; index < record.rows.length; index++) {
      const offset = index * 6, layer = flat[offset + 2];
      if (!state.visibleLayers[grain].has(layer)) continue;
      const ax = flat[offset] - oldShift[0], ay = flat[offset + 1] - oldShift[1];
      const px = a00 * ax + a01 * ay + shift[0], py = a10 * ax + a11 * ay + shift[1];
      if (!sideVisibleXY(px, py, grain)) continue;
      const x = ox + (cosine * px - sine * py - cx) * r.width / width;
      const y = oy - (sine * px + cosine * py - cy) * r.height / height;
      if (x >= r.left && x <= r.left + r.width && y >= r.top && y <= r.top + r.height) {
        const at = record.count++;
        record.indices[at] = index; record.x[at] = x; record.y[at] = y; record.layers.add(layer);
      }
    }
    const polar = Math.atan2(f[1][0] - f[0][1], f[0][0] + f[1][1]) * 180 / Math.PI;
    const rotation = polar + (1 - 2 * grain) * state.angle / 2;
    preview.reference_axes.push([rotate([1, 0], rotation), rotate([0, 1], rotation)]);
  }
  return preview;
}
function visibleData() {
  const transform = viewTransform();
  const selection = `${[...state.visibleLayers[0]]}|${[...state.visibleLayers[1]]}|${state.boundary.flat()}|${state.regions}|${localMatchingActive()}`;
  if (visibilityCache?.pattern === pattern && visibilityCache.transform === transform &&
      visibilityCache.selection === selection) return visibilityCache;
  const {DenseRows, SelectedRows} = window.DichromaticRenderData;
  const makeSelection = (source, stride, local = false) => {
    const rows = DenseRows.from(source || [], stride);
    const result = {rows, indices: new Uint32Array(rows.length), x: new Float64Array(rows.length),
      y: new Float64Array(rows.length), count: 0, layers: new Set(),
      spatial: window.DichromaticSpatialIndex
        ? new window.DichromaticSpatialIndex.RowSpatialIndex(rows, {midpoints: local}) : null};
    if (local) { result.x2 = new Float64Array(rows.length); result.y2 = new Float64Array(rows.length); }
    result.points = new SelectedRows(rows, result);
    return result;
  };
  // Reuse projected buffers and index selections across pans; no row arrays
  // or per-atom records are allocated during a redraw.
  const data = visibilityCache?.pattern === pattern ? visibilityCache : {
    pattern, atoms: [makeSelection(pattern?.grains[0], 6), makeSelection(pattern?.grains[1], 6)],
    cslMarkers: makeSelection(pattern?.coincidences, 3),
    localMarkers: makeSelection(pattern?.local, 5, true), layerCounts: new Map(), maxLocalSeparation: 0,
  };
  data.transform = transform; data.selection = selection; data.revision = ++visibleRevision;
  data.points = [data.atoms[0].points, data.atoms[1].points];
  data.csl = data.cslMarkers.points; data.local = data.localMarkers.points;
  data.layerCounts.clear(); data.maxLocalSeparation = 0;
  data.minLocalSeparation = Infinity; data.totalLocalSeparation = 0;
  const r = transform.rect;
  const {cosine, sine, cx, cy, ox, oy, width, height} = transform;
  for (let grain = 0; grain < 2; grain++) {
    const record = data.atoms[grain], flat = record.rows.flat;
    record.count = 0; record.layers.clear();
    const candidates = record.spatial?.queryViewport(transform);
    const length = candidates?.length ?? record.rows.length;
    for (let cursor = 0; cursor < length; cursor++) {
      const index = candidates ? candidates[cursor] : cursor;
      const offset = index * 6, px = flat[offset], py = flat[offset + 1], layer = flat[offset + 2];
      if (!state.visibleLayers[grain].has(layer) || !sideVisibleXY(px, py, grain)) continue;
      const x = ox + (cosine * px - sine * py - cx) * r.width / width;
      const y = oy - (sine * px + cosine * py - cy) * r.height / height;
      if (x >= r.left && x <= r.left + r.width && y >= r.top && y <= r.top + r.height) {
        const at = record.count++;
        record.indices[at] = index; record.x[at] = x; record.y[at] = y;
        record.layers.add(layer);
      }
    }
  }
  // Two different grains match columns of any layers; G2 layers come separately.
  const cslPartners = pattern?.coincidence_partners, localPartners = pattern?.local_partners;
  const csl = data.cslMarkers, common = csl.rows.flat;
  csl.count = 0;
  const commonCandidates = csl.spatial?.queryViewport(transform);
  const commonLength = commonCandidates?.length ?? csl.rows.length;
  for (let cursor = 0; cursor < commonLength; cursor++) {
    const index = commonCandidates ? commonCandidates[cursor] : cursor;
    const offset = index * 3, px = common[offset], py = common[offset + 1], layer = common[offset + 2];
    const layer2 = cslPartners ? cslPartners[index] : layer;
    if (!state.visibleLayers[0].has(layer) || !state.visibleLayers[1].has(layer2) ||
        !sideVisibleXY(px, py, 0) || !sideVisibleXY(px, py, 1)) continue;
    const x = ox + (cosine * px - sine * py - cx) * r.width / width;
    const y = oy - (sine * px + cosine * py - cy) * r.height / height;
    if (x >= r.left && x <= r.left + r.width && y >= r.top && y <= r.top + r.height) {
      const at = csl.count++;
      csl.indices[at] = index; csl.x[at] = x; csl.y[at] = y;
      data.layerCounts.set(layer, (data.layerCounts.get(layer) || 0) + 1);
    }
  }
  const local = data.localMarkers, pairs = local.rows.flat;
  local.count = 0;
  if (localMatchingActive()) {
    const localCandidates = local.spatial?.queryViewport(transform);
    const localLength = localCandidates?.length ?? local.rows.length;
    for (let cursor = 0; cursor < localLength; cursor++) {
      const index = localCandidates ? localCandidates[cursor] : cursor;
      const offset = index * 5, ax = pairs[offset], ay = pairs[offset + 1],
        bx = pairs[offset + 2], by = pairs[offset + 3], layer = pairs[offset + 4];
      const layer2 = localPartners ? localPartners[index] : layer;
      if (!state.visibleLayers[0].has(layer) || !state.visibleLayers[1].has(layer2) ||
          !sideVisibleXY(ax, ay, 0) || !sideVisibleXY(bx, by, 1)) continue;
      const mx = (ax + bx) / 2, my = (ay + by) / 2;
      const x = ox + (cosine * mx - sine * my - cx) * r.width / width;
      const y = oy - (sine * mx + cosine * my - cy) * r.height / height;
      if (x >= r.left && x <= r.left + r.width && y >= r.top && y <= r.top + r.height) {
        const at = local.count++;
        local.indices[at] = index;
        local.x[at] = ox + (cosine * ax - sine * ay - cx) * r.width / width;
        local.y[at] = oy - (sine * ax + cosine * ay - cy) * r.height / height;
        local.x2[at] = ox + (cosine * bx - sine * by - cx) * r.width / width;
        local.y2[at] = oy - (sine * bx + cosine * by - cy) * r.height / height;
        const distance = Math.hypot(ax - bx, ay - by);
        data.maxLocalSeparation = Math.max(data.maxLocalSeparation, distance);
        data.minLocalSeparation = Math.min(data.minLocalSeparation, distance);
        data.totalLocalSeparation += distance;
      }
    }
  }
  visibilityCache = data;
  return data;
}
function renderRequest() {
  if (angleSliderDragging) { scheduleDraw(); return angleDragFinished.promise; }
  clearTimeout(renderTimer);
  renderPending?.finish();
  renderError = undefined;
  const pending = {settled: false};
  pending.promise = new Promise(resolve => {
    pending.finish = () => { pending.settled = true; resolve(); };
  });
  renderPending = pending;
  if (!postToWorker({type: "cancel", action: "render"})) {
    renderError = workerFailure;
    pending.finish(); return pending.promise;
  }
  const generation = ++renderGeneration;
  scheduleDraw();
  renderTimer = setTimeout(async () => {
    try {
      viewSize();
      const modelCenter = rotate(state.center, -state.displayRotation);
      const dimensions = renderDimensions();
      const parameters = clone(currentRenderParameters());
      const signature = JSON.stringify(parameters);
      if (renderCoverage?.signature === signature && coveredView(renderCoverage)) {
        if (!angleSliderDragging) anglePreview = undefined;
        draw(); updateSummary(); setStatus("Ready · choose an interaction tool"); return;
      }
      setStatus("Calculating lattice…");
      const raw = await request("render", {
        ...parameters, width: dimensions.width, height: dimensions.height, center: modelCenter,
      });
      if (angleSliderDragging || generation !== renderGeneration ||
          signature !== JSON.stringify(currentRenderParameters())) return;
      const result = window.DichromaticRenderData.decodeRenderResult(raw);
      if (result.angle !== parameters.angle) throw new Error("The engine returned a different physical angle. Recalculate the view.");
      pattern = result;
      anglePreview = undefined;
      renderCoverage = {signature: JSON.stringify({...parameters, angle: result.angle}),
        center: modelCenter, ...dimensions};
      $("engine-overlay").classList.add("hidden");
      document.querySelector(".control-pane").classList.remove("loading");
      $("tutorial-start").disabled = false;
      $("tutorial-start").title = "Explore the controls with a guided tutorial";
      draw();
      updateSummary();
      setStatus("Ready · choose an interaction tool");
    } catch (error) {
      if (generation === renderGeneration) { renderError = error; fail(error); }
    } finally { pending.finish(); }
  }, 45);
  return pending.promise;
}
function coveredView(coverage) {
  for (const x of [-state.width / 2, state.width / 2]) {
    for (const y of [-state.height / 2, state.height / 2]) {
      const point = rotate([state.center[0] + x, state.center[1] + y], -state.displayRotation);
      if (Math.abs(point[0] - coverage.center[0]) > coverage.width / 2 ||
          Math.abs(point[1] - coverage.center[1]) > coverage.height / 2) return false;
    }
  }
  return true;
}

function resizeCanvas() {
  const rect = canvasMetrics || refreshCanvasMetrics();
  const dpr = Math.min(devicePixelRatio || 1, 2);
  const width = Math.max(1, Math.round(rect.width * dpr));
  const height = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
function marker(context, x, y, radius, symbol, stroke, fill, lineWidth = 1.25) {
  context.beginPath();
  if (symbol === "o" || symbol?.startsWith("number:")) {
    context.arc(x, y, radius, 0, Math.PI * 2);
  } else if (symbol === "+" || symbol === "x") {
    const a = symbol === "x" ? Math.PI / 4 : 0;
    for (let i = 0; i < 2; i++) {
      const t = a + i * Math.PI / 2;
      context.moveTo(x - radius * Math.cos(t), y - radius * Math.sin(t));
      context.lineTo(x + radius * Math.cos(t), y + radius * Math.sin(t));
    }
  } else {
    const sides = {d:4,t:3,s:4,p:5,h:6,star:10,t1:3,t2:3,t3:3}[symbol] || 6;
    const start = {d: 0, s: -Math.PI / 4, t1: Math.PI / 2, t2: 0, t3: Math.PI}[symbol] ?? -Math.PI / 2;
    for (let i = 0; i < sides; i++) {
      const rad = start + i * Math.PI * 2 / sides;
      const rr = symbol === "star" && i % 2 ? radius * .44 : radius;
      const px = x + rr * Math.cos(rad), py = y + rr * Math.sin(rad);
      if (!i) context.moveTo(px, py); else context.lineTo(px, py);
    }
    context.closePath();
  }
  if (fill) { context.fillStyle = fill; context.fill(); }
  context.strokeStyle = stroke;
  context.lineWidth = lineWidth;
  context.stroke();
  if (symbol?.startsWith("number:")) {
    context.save();
    context.textAlign = "center"; context.textBaseline = "middle";
    context.font = `bold ${Math.max(6, Math.min(10, radius * 1.3))}px Arial`;
    context.fillStyle = fill ? "#ffffff" : stroke;
    context.fillText(symbol.slice(7), x, y + .5);
    context.restore();
  }
}
function drawGrid(context, r) {
  context.fillStyle = "#ffffff";
  context.fillRect(0, 0, canvas.clientWidth, canvas.clientHeight);
  context.save();
  context.beginPath(); context.rect(r.left, r.top, r.width, r.height); context.clip();
  const xMin = state.center[0] - state.width / 2, xMax = state.center[0] + state.width / 2;
  const yMin = state.center[1] - state.height / 2, yMax = state.center[1] + state.height / 2;
  for (let step of [0.25, 1]) {
    context.beginPath();
    context.strokeStyle = step === 1 ? "#d9e1ea" : "#ebeff4";
    context.lineWidth = 1;
    for (let x = Math.ceil(xMin / step) * step; x <= xMax; x += step) {
      const px = r.left + (x - xMin) / state.width * r.width;
      context.moveTo(px, r.top); context.lineTo(px, r.top + r.height);
    }
    for (let y = Math.ceil(yMin / step) * step; y <= yMax; y += step) {
      const py = r.top + (yMax - y) / state.height * r.height;
      context.moveTo(r.left, py); context.lineTo(r.left + r.width, py);
    }
    context.stroke();
  }
  context.restore();
  context.strokeStyle = "#8498c0";
  context.strokeRect(r.left + .5, r.top + .5, r.width, r.height);
  context.fillStyle = "#52627b"; context.font = "11px Arial";
  for (let x = Math.ceil(xMin); x <= xMax; x++) {
    const px = r.left + (x - xMin) / state.width * r.width;
    context.textAlign = "center"; context.fillText(String(x), px, r.top + r.height + 14);
  }
  for (let y = Math.ceil(yMin); y <= yMax; y++) {
    const py = r.top + (yMax - y) / state.height * r.height;
    context.textAlign = "right"; context.fillText(String(y), r.left - 5, py + 4);
  }
  context.textAlign = "start";
}
function cellCorners(cell) {
  const c = cell.cell;
  const origin = state.manualFit ? state.manualFit.origin : [0, 0];
  return [origin, [origin[0] + c[0][0], origin[1] + c[1][0]],
    [origin[0] + c[0][0] + c[0][1], origin[1] + c[1][0] + c[1][1]],
    [origin[0] + c[0][1], origin[1] + c[1][1]]];
}
function drawPolygon(context, points, color, dash = [], fill = null, width = 2) {
  if (points.length < 2) return;
  context.save(); context.strokeStyle = color; context.lineWidth = width;
  context.setLineDash(dash); context.beginPath();
  points.forEach((point, i) => { const [x, y] = screen(point); if (!i) context.moveTo(x, y); else context.lineTo(x, y); });
  if (points.length === 4) context.closePath();
  if (fill) { context.fillStyle = fill; context.fill(); }
  context.stroke(); context.restore();
}
function drawVector(context) {
  const points = state.atoms.map(atom => atom.position);
  drawPolygon(context, points, "#9347aa");
  if (points.length !== 2) return;
  const [x1, y1] = screen(points[0]);
  const [x2, y2] = screen(points[1]);
  const dx = x2 - x1, dy = y2 - y1;
  const length = Math.hypot(dx, dy);
  if (length <= 4) return;
  const ux = dx / length, uy = dy / length;
  const tipOffset = Math.min(8, length * .25);
  const headLength = Math.min(18, (length - tipOffset) * .6);
  const halfWidth = Math.min(7, headLength * .4);
  const tipX = x2 - ux * tipOffset, tipY = y2 - uy * tipOffset;
  const baseX = tipX - ux * headLength, baseY = tipY - uy * headLength;
  context.save();
  context.fillStyle = "#9347aa"; context.strokeStyle = "#9347aa"; context.lineWidth = 1.2;
  context.beginPath();
  context.moveTo(tipX, tipY);
  context.lineTo(baseX - uy * halfWidth, baseY + ux * halfWidth);
  context.lineTo(baseX + uy * halfWidth, baseY - ux * halfWidth);
  context.closePath(); context.fill(); context.stroke();
  context.restore();
}
function clippedBoundary() {
  if (state.boundary.length !== 2) return null;
  const first = screen(state.boundary[0]), second = screen(state.boundary[1]);
  return clippedLine(first, [second[0] - first[0], second[1] - first[1]]);
}
function clippedLine(first, direction) {
  if (Math.hypot(...direction) < 1e-10) return null;
  const r = plotRect();
  const limits = [[r.left, r.left + r.width], [r.top, r.top + r.height]];
  let start = -Infinity, end = Infinity;
  for (let axis = 0; axis < 2; axis++) {
    if (Math.abs(direction[axis]) < 1e-10) {
      if (first[axis] < limits[axis][0] || first[axis] > limits[axis][1]) return null;
      continue;
    }
    const bounds = limits[axis].map(value => (value - first[axis]) / direction[axis]);
    start = Math.max(start, Math.min(...bounds));
    end = Math.min(end, Math.max(...bounds));
  }
  if (start >= end) return null;
  return [start, end].map(t => [first[0] + t * direction[0], first[1] + t * direction[1]]);
}
// Trace directions come from the shared crystallography core. The anchor is
// one point in the analysis plane, independent of either grain's translation.
function selectedGuides(guides) {
  return (guides || []).filter(g => state.guides.families[g.grain].includes(g.family));
}
function guideLines() {
  if (!state.guides.enabled) return [];
  const guides = currentPattern() ? pattern.guides : previewVisibleData()?.guides;
  return traceLines(selectedGuides(guides), state.guides.anchor);
}
function traceLines(guides, anchor) {
  const origin = screen(anchor), lines = [], r = plotRect();
  for (const guide of guides) {
    const [x, y] = rotate(guide.vector, state.displayRotation);
    const ends = clippedLine(origin, [x * r.width / state.width, -y * r.height / state.height]);
    if (!ends) continue;
    // Opposite ends for coincident G1/G2 traces, regardless of vector sign.
    if (((Math.abs(x) >= Math.abs(y) ? x : y) > 0) === (guide.grain === 0)) ends.reverse();
    lines.push({guide, ends});
  }
  return lines;
}
function drawGuideLines(context, lines) {
  if (!lines.length) return;
  context.save();
  context.lineWidth = 1.4; context.globalAlpha = .78; context.setLineDash([6, 4]);
  for (const {guide, ends} of lines) {
    context.strokeStyle = guide.preview ? "#17212b" : state.colors[guide.grain];
    context.lineDashOffset = guide.preview ? 0 : guide.grain * 5;
    context.setLineDash(guide.preview ? [2, 4] : [6, 4]);
    context.beginPath(); context.moveTo(...ends[0]); context.lineTo(...ends[1]); context.stroke();
  }
  context.restore();
}
function drawGuideLabels(context, lines, r) {
  if (!lines.length) return;
  const occupied = [{left:48, top:48, width:300, height:80}];
  if (state.referenceAxes) occupied.push(referenceAxesBounds(r));
  context.save(); context.font = "bold 11px Arial";
  context.textAlign = "left"; context.textBaseline = "middle";
  for (const {guide, ends} of lines) {
    const text = guide.label ?? guide[state.guides.label], width = (context.measureText(text)?.width ?? text.length * 6) + 8;
    const height = 17;
    // Try both edges and then slide inward along the trace to avoid crowding.
    for (const t of [0, 1, .1, .9, .2, .8, .3, .7]) {
      const x = ends[0][0] * (1-t) + ends[1][0] * t;
      const y = ends[0][1] * (1-t) + ends[1][1] * t;
      const left = Math.max(r.left+3, Math.min(x - width/2, r.left+r.width-width-3));
      const top = Math.max(r.top+3, Math.min(y - height/2, r.top+r.height-height-3));
      if (occupied.some(b => left < b.left+b.width+2 && left+width+2 > b.left &&
                            top < b.top+b.height+2 && top+height+2 > b.top)) continue;
      occupied.push({left, top, width, height});
      context.fillStyle = "#ffffffef"; context.fillRect(left, top, width, height);
      context.fillStyle = guide.preview ? "#17212b" : state.colors[guide.grain];
      context.fillText(text, left+4, top+height/2);
      break;
    }
  }
  context.restore();
}
function drawBoundary(context, showExperimental) {
  const ends = clippedBoundary();
  if (ends) {
    context.save(); context.strokeStyle = "#17212b"; context.lineWidth = 2.4;
    context.beginPath(); context.moveTo(...ends[0]); context.lineTo(...ends[1]);
    context.stroke(); context.restore();
  }
  if (showExperimental && $("gb-vectors").checked) drawRepeatVectors(context);
  state.boundary.forEach((point, i) => {
    const [x, y] = screen(point);
    if (!inView(point)) return;
    marker(context, x, y, 9, "o", "#111827", "#ffffff");
    context.fillStyle = "#23334b"; context.fillText(`B${i + 1}`, x + 10, y - 9);
  });
}
function drawAtoms(context, clean = false) {
  const visible = currentPattern() ? visibleData() : !clean && context === ctx ? previewVisibleData() : null;
  if (!visible) return;
  const r = plotRect();
  context.save(); context.beginPath(); context.rect(r.left, r.top, r.width, r.height); context.clip();
  let gpuCanvas = null;
  if (context === ctx && !clean && window.DichromaticGPU &&
      visible.atoms[0].count + visible.atoms[1].count >= 12000) {
    if (gpuRenderer === undefined) gpuRenderer = window.DichromaticGPU.createRenderer({onRestored: scheduleDraw});
    if (gpuRenderer) {
      const metrics = canvasMetrics || refreshCanvasMetrics();
      gpuCanvas = gpuRenderer.render({width: metrics.width, height: metrics.height,
        dpr: Math.min(devicePixelRatio || 1, 2), plot: r, atoms: visible.atoms,
        revision: visible.revision, colors: state.colors, symbols: state.symbols, sizes: state.sizes, scale: state.scale});
    }
  }
  if (gpuCanvas) {
    context.drawImage(gpuCanvas, 0, 0, canvasMetrics.width, canvasMetrics.height);
  } else {
    for (let grain = 0; grain < 2; grain++) {
      const atoms = visible.atoms[grain];
      for (let index = 0; index < atoms.count; index++) {
        const layer = atoms.rows.flat[atoms.indices[index] * 6 + 2], x = atoms.x[index], y = atoms.y[index];
        const radius = Math.max(2, Math.min(8, 4.5 * (state.sizes[layer] || 1) / Math.sqrt(state.scale)));
        marker(context, x, y, radius, state.symbols[layer],
          grain === 0 ? "#2e6799" : state.colors[1], grain === 0 ? state.colors[0] : null);
      }
    }
  }
  if (!clean) {
    const csl = visible.cslMarkers;
    for (let index = 0; index < csl.count; index++) {
      const layer = csl.rows.flat[csl.indices[index] * 3 + 2];
      marker(context, csl.x[index], csl.y[index], 10, state.symbols[layer], "#e5a50a", null, 2.2);
    }
    const local = visible.localMarkers;
    for (let index = 0; index < local.count; index++) {
      const x1 = local.x[index], y1 = local.y[index], x2 = local.x2[index], y2 = local.y2[index];
      context.strokeStyle = "#aa45bb"; context.lineWidth = 1.4; context.setLineDash([2, 2]);
      context.beginPath(); context.moveTo(x1, y1); context.lineTo(x2, y2); context.stroke(); context.setLineDash([]);
      context.beginPath(); context.arc((x1 + x2) / 2, (y1 + y2) / 2, 10, 0, Math.PI * 2);
      context.strokeStyle = "#aa45bb"; context.lineWidth = 2; context.stroke();
    }
  }
  context.restore();
}
function draw() {
  if (drawFrame !== undefined) { cancelAnimationFrame(drawFrame); drawFrame = undefined; }
  // Held angle previews also paint after a resize, while their numerical
  // request intentionally waits. Keep equal model-axis scales in every frame.
  viewSize(refreshCanvasMetrics());
  resizeCanvas();
  const r = plotRect();
  drawGrid(ctx, r);
  // Keep plot overlays, including the supercell, inside the plotted axes.
  ctx.save();
  ctx.beginPath();
  ctx.rect(r.left, r.top, r.width, r.height);
  ctx.clip();
  const guides = [...guideLines(), ...boundaryTraces()];
  drawGuideLines(ctx, guides);
  const showExperimental = $("experimental-overlays").checked;
  if (showExperimental) {
    for (const panel of experiments) panel.underlay?.(ctx);
  }
  drawAtoms(ctx);
  drawGuideLabels(ctx, guides, r);
  if (state.showCell) {
    const cell = state.nearCell || (currentPattern() ? pattern?.exact_cell : null);
    if (cell) drawPolygon(ctx, cellCorners(cell), "#0d9fa1", [7, 4]);
  }
  if (state.manual.length) {
    for (let grain = 0; grain < 2; grain++) {
      drawPolygon(ctx, state.manual.map(v => v.endpoints[grain]), state.colors[grain]);
    }
    state.manual.forEach((v, i) => {
      const [x, y] = screen(v.position);
      ctx.fillStyle = "#27405f"; ctx.font = "bold 11px Arial";
      ctx.fillText(`C${i + 1}`, x + 8, y - 7);
    });
  }
  if (state.boundary.length) drawBoundary(ctx, showExperimental);
  if (showExperimental) {
    for (const panel of experiments) panel.draw?.(ctx);
    if (state.translationCorners.length === 2 || (state.translationCorners.length === 1 && translationPreview)) {
      const [xmin, xmax, ymin, ymax] = translationBounds(translationPreview ? [state.translationCorners[0], translationPreview] : state.translationCorners);
      drawPolygon(ctx, [[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]], "#b7791f", [5, 3], "#fbbf241f");
    } else if (state.translationCorners.length === 1) {
      marker(ctx, ...screen(state.translationCorners[0]), 6, "+", "#b7791f", null, 2);
    }
  }
  if (state.atoms.length) {
    drawVector(ctx);
    // Each endpoint label takes the color of the grain it was picked from.
    ctx.font = "bold 11px Arial";
    state.atoms.forEach((v, i) => { const [x, y] = screen(v.position); ctx.fillStyle = state.colors[v.grain]; ctx.fillText(`P${i + 1}`, x + 6, y - 7); });
  }
  ctx.restore();
  ctx.strokeStyle = "#8498c0";
  ctx.strokeRect(r.left + .5, r.top + .5, r.width, r.height);
  if (state.referenceAxes) drawReferenceAxes(ctx, r);
  updateReferenceAxesToggle();
  positionVectorAnnotation();
  drawLegend();
}
function scheduleDraw() {
  if (drawFrame !== undefined) return;
  drawFrame = requestAnimationFrame(() => { drawFrame = undefined; draw(); });
}
function updateReferenceAxesToggle() {
  const button = $("reference-axes-toggle");
  const box = referenceAxesBounds(plotRect());
  button.style.left = `${state.referenceAxes ? box.left + box.width - 57 : box.left}px`;
  button.style.top = state.referenceAxes ? `${box.top + 4}px` : "";
  button.style.bottom = state.referenceAxes ? "" : "8px";
  button.textContent = state.referenceAxes ? "Axes −" : "Axes +";
  button.setAttribute("aria-label", state.referenceAxes ? "Hide grain reference axes" : "Show grain reference axes");
  button.setAttribute("aria-pressed", String(state.referenceAxes));
}
function positionVectorAnnotation() {
  const annotation = $("vector-annotation");
  if (state.referenceAxes && currentPattern() && pattern?.reference_axes && metadata?.reference_labels) {
    const annotationBottom = referenceAxesBounds(plotRect()).top - 10;
    annotation.style.bottom = `${canvas.clientHeight - annotationBottom}px`;
    annotation.style.maxHeight = `${Math.max(1, annotationBottom - 45)}px`;
  } else {
    annotation.style.bottom = "42px";
    annotation.style.maxHeight = "";
  }
}
function referenceAxesBounds(r) {
  return {left: r.left + 14, top: r.top + r.height - 138, width: 178, height: 123};
}
function drawReferenceAxes(context, r) {
  const axes = currentPattern() ? pattern?.reference_axes : previewVisibleData()?.reference_axes;
  if (!axes || !metadata?.reference_labels) return;
  const box = referenceAxesBounds(r);
  const x = box.left + 68, y = box.top + 67;
  context.save();
  context.fillStyle = "#fffffff0"; context.strokeStyle = "#cbd5e1";
  context.fillRect(box.left, box.top, box.width, box.height);
  context.strokeRect(box.left + .5, box.top + .5, box.width - 1, box.height - 1);
  for (let grain = 0; grain < 2; grain++) {
    for (let axis = 0; axis < 2; axis++) {
      const direction = rotate(axes[grain][axis], state.displayRotation);
      context.strokeStyle = state.colors[grain]; context.fillStyle = state.colors[grain];
      context.lineWidth = 2; context.beginPath(); context.moveTo(x, y);
      const ex = x + direction[0] * 31, ey = y - direction[1] * 31;
      context.lineTo(ex, ey); context.stroke();
      context.beginPath(); context.arc(ex, ey, 2.5, 0, Math.PI * 2); context.fill();
      context.font = "10px Arial";
      // Grains with different tilt axes label different [uvw] directions.
      const labels = metadata.grains?.[grain]?.reference_labels ?? metadata.reference_labels;
      context.fillText(labels[axis], ex + direction[0] * 8 - 13,
                       ey - direction[1] * 8 + 3);
    }
  }
  context.restore();
}
function plotLegendEntries() {
  if (!metadata) return [];
  const entries = [];
  const layers = [...new Set([...state.visibleLayers[0], ...state.visibleLayers[1]])]
    .filter(layer => layer >= 0 && layer < metadata.layers).sort((a, b) => a - b);
  for (const layer of layers.slice(0, 6)) {
    for (let grain = 0; grain < 2; grain++) {
      if (!state.visibleLayers[grain].has(layer) || layer >= grainLayers(grain)) continue;
      const name = layer < 26 ? String.fromCharCode(65 + layer) : `L${layer + 1}`;
      entries.push({label: `G${grain + 1} · ${name}`, symbol: state.symbols[layer],
        stroke: grain ? state.colors[1] : "#2e6799", fill: grain ? null : state.colors[0], lineWidth: 1.25});
    }
  }
  if (layers.length > 6) entries.push({label: `+${layers.length - 6} layers`});
  if (visibleCSL().length) entries.push({label: metadata.homophase === false ? "Coincident column" : "CSL",
    symbol: "o", stroke: "#e5a50a", fill: null, lineWidth: 2.2});
  if (visibleLocal().length) entries.push({label: "Near pair", symbol: "o", stroke: "#aa45bb", fill: null, lineWidth: 2});
  return entries;
}
function drawLegendMarker(context, entry, x, y) {
  if (!entry.symbol) return;
  marker(context, x, y, 6, entry.symbol, entry.stroke, entry.fill, entry.lineWidth);
}
function drawLegend() {
  const entries = plotLegendEntries(), container = $("plot-legend");
  const dpr = Math.min(globalThis.devicePixelRatio || 1, 2);
  const signature = JSON.stringify([entries, dpr]);
  if (container.dataset.legendSignature === signature) return;
  container.dataset.legendSignature = signature;
  setHTML(container, entries.map((entry, index) => `<span>${entry.symbol ? `<canvas class="legend-marker" data-legend-index="${index}"` +
    ` data-symbol="${escapeHtml(entry.symbol)}" aria-hidden="true" style="width:18px;height:18px"></canvas>` : ""}` +
    `${escapeHtml(entry.label)}</span>`).join(""));
  for (const icon of document.querySelectorAll("#plot-legend canvas")) {
    icon.width = icon.height = Math.round(18 * dpr);
    const context = icon.getContext("2d");
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawLegendMarker(context, entries[Number(icon.dataset.legendIndex)], 9, 9);
  }
}
function drawPlotLegend(context, entries = plotLegendEntries()) {
  if (!entries.length) return;
  const columns = Math.min(3, entries.length), rows = Math.ceil(entries.length / columns);
  context.save();
  context.fillStyle = "#ffffffeb";
  context.fillRect(48, 48, columns * 96 + 8, rows * 19 + 10);
  context.strokeStyle = "#cdd8e4";
  context.strokeRect(48.5, 48.5, columns * 96 + 7, rows * 19 + 9);
  context.font = "11px Arial"; context.textAlign = "left"; context.textBaseline = "middle";
  entries.forEach((entry, index) => {
    const x = 59 + index % columns * 96, y = 63 + Math.floor(index / columns) * 19;
    drawLegendMarker(context, entry, x, y);
    context.fillStyle = "#293b59";
    context.fillText(entry.label, x + (entry.symbol ? 12 : 0), y);
  });
  context.restore();
}

function updateSummary() {
  updateTranslationControls();
  if (!metadata) return;
  updateGuideControls();
  updateBoundaryIndex();
  updatePeriodicity();
  for (const [id, mode] of [["pick-gb","boundary"],["pick-vector","vector"],["pick-cell","cell"]]) {
    $(id).classList.toggle("selected", state.mode === mode);
  }
  const homophase = metadata.homophase !== false;
  const name = homophase ? `${state.lattice} ⟨${state.axis}⟩` : metadata.label;
  const preset = currentPattern() && pattern?.preset ? ` · ${pattern.preset}` : "";
  $("control-title").textContent = `${name} ${homophase ? "GB" : "interface"}`;
  $("control-units").textContent = homophase || metadata.scale === 1
    ? "Coordinates in a₀ · 1 = one lattice constant"
    : `Coordinates in a₀ of G1 · a₀(G2)/a₀(G1) = ${metadata.scale.toPrecision(6)}`;
  const rounded = state.angle.toFixed(2);
  const titleAngle = Math.abs(Number(rounded) - state.angle) <= 1e-10 || exactPreset() ? rounded : state.angle.toFixed(8);
  $("plot-title").textContent = `${name} dichromatic pattern · θ = ${titleAngle}°${preset}`;
  $("angle-hint").textContent = `Exact θ = ${state.angle.toFixed(8)}° · allowed 0–${metadata.max_angle}°`;
  $("layer-info").textContent = homophase
    ? `${metadata.layers} axial layers per grain · spacing = ${metadata.layer_spacing.toPrecision(5)} a₀ · axial repeat = ${metadata.axial_period.toPrecision(5)} a₀. CSL and near pairs require visibility in both grains.`
    : metadata.grains.map((grain, index) => `G${index + 1} ${grain.lattice} ${grain.axis_label}: ${grain.layers} layers · spacing ${grain.layer_spacing.toPrecision(5)} a₀ · repeat ${grain.axial_period.toPrecision(5)} a₀`).join("\n") +
      `\nLengths in G1's a₀ (a₀(G2)/a₀(G1) = ${metadata.scale.toPrecision(6)}). Grain layers are unrelated: coincident columns and near pairs match projected columns of any visible G1/G2 layers.`;
  $("gb-options").classList.toggle("hidden", state.boundary.length !== 2);
  $("near-toggle").textContent = state.nearEnabled ? "Disable Near-CSL" : "Enable Near-CSL";
  $("near-toggle").classList.toggle("selected", state.nearEnabled);
  const imported = state.nearCell && !state.manualFit;
  $("near-toggle").disabled = !!state.manualFit || !!imported;
  $("restore-imported").hidden = !imported;
  $("pick-cell").disabled = !!state.manualFit;
  $("manual-strain").disabled = $("manual-rotation").disabled = !!state.manualFit;
  $("undo-cell").disabled = !!state.manualFit || !state.manual.length;
  $("clear-cell").disabled = !!state.manualFit || !state.manual.length;
  $("local-distance").disabled = !localMatchingActive();
  const nearInfo = $("near-info");
  if (imported) nearInfo.textContent = "Imported periodic cell. Restore the unstrained lattices before local matching.";
  else if (state.manualFit) nearInfo.textContent = "Local cell · bulk strain applied.";
  else if (!state.nearEnabled) nearInfo.textContent = "Off. Enable Near-CSL for local matching.";
  else if (currentPattern() && pattern?.local) {
    const visible = visibleData(), count = visible.localMarkers.count;
    const stats = count ? [visible.minLocalSeparation, visible.totalLocalSeparation / count,
      visible.maxLocalSeparation].map(d => d.toFixed(5)).join(" / ") : "—";
    nearInfo.textContent = `${homophase ? "Local same-layer mutual nearest pairs" : "Mutual nearest projected columns (any G1/G2 layers)"}\nVisible pairs: ${count}\nd/a₀ min / mean / max: ${stats}\nCurrent atom positions retained.`;
  } else nearInfo.textContent = "Updating local matches…";
  $("fit-cell").disabled = !(state.nearCell || (currentPattern() ? pattern?.exact_cell : null));
  $("complete-cell").disabled = uniformStrainBlocked() || !(state.manual.length === 2 || state.manual.length === 3);
  $("fit-manual").disabled = !state.manual.length;
  $("apply-strain").disabled = uniformStrainBlocked() || state.manual.length !== 4 ||
    !state.nearEnabled && !state.manualFit ||
    !state.manual.some(v => v.source !== "CSL") && !state.manualFit;
  $("apply-strain").textContent = state.manualFit ? "Restore original local structure" : "Apply bulk strain to selected cell";
  $("manual-near-hint").hidden = state.nearEnabled || state.manual.length !== 4 ||
    !state.manual.some(vertex => vertex.source === "symmetry");
  $("manual-info").textContent = state.manual.length
    ? `Selected ${state.manual.length}/4 vertices in ${homophase ? `layer ${state.manual[0].layer + 1}` : `G1 layer ${state.manual[0].layer + 1} / G2 layer ${vertexLayer2(state.manual[0]) + 1}`}.\n${$("manual-info").dataset.count || "Continue around the perimeter in the same layer."}`
    : "No manual cell. Pick one layer; each grain is counted inside its own four actual atom vertices.";
  $("field-label").textContent = `${state.scale.toFixed(1)}×`;
  $("angle-number").value = rounded;
  $("angle-slider").value = String(state.angle);
  $("rotation-number").value = String(state.displayRotation);
  $("rotation-slider").value = String(state.displayRotation);
}
function grainLayers(grain) {
  return metadata?.grain_layers?.[grain] ?? metadata?.layers ?? 0;
}
function allGrainLayers() {
  return [0, 1].map(grain => new Set(Array.from({length: grainLayers(grain)}, (_, i) => i)));
}
function vertexLayer2(vertex) {
  return vertex.layer2 ?? vertex.layer;
}
function manualLayers() {
  // One shared layer for a homophase bicrystal; otherwise one per grain.
  const vertex = state.manual[0];
  if (!vertex) return undefined;
  return metadata?.homophase === false ? [vertex.layer, vertexLayer2(vertex)] : vertex.layer;
}
function exactPreset() {
  // Match the engine's exact-preset label, independent of manual input snapping.
  return metadata.presets.find(p => Math.abs(p.angle - state.angle) <= 1e-10);
}
function rebuildPreset() {
  $("preset-label").textContent = metadata.homophase === false ? "Orientation relationship" : "CSL preset";
  $("preset").replaceChildren(new Option("Custom angle", ""));
  for (const preset of metadata.presets) $("preset").add(new Option(preset.label, String(preset.angle)));
  const found = exactPreset();
  $("preset").value = found ? String(found.angle) : "";
}
function rebuildLayers() {
  const checks = $("layer-checks"); checks.replaceChildren();
  const appearance = $("appearance-layers"); appearance.replaceChildren();
  for (let layer = 0; layer < metadata.layers; layer++) {
    for (let grain = 0; grain < 2; grain++) {
      if (layer >= grainLayers(grain)) { checks.append(document.createElement("span")); continue; }
      const label = document.createElement("label");
      const check = document.createElement("input"); check.type = "checkbox";
      check.checked = state.visibleLayers[grain].has(layer);
      check.addEventListener("change", () => {
        if (check.checked) state.visibleLayers[grain].add(layer);
        else state.visibleLayers[grain].delete(layer);
        draw(); updateSummary(); setStatus("Layer visibility updated");
      });
      label.append(check, ` G${grain + 1} ${layer < 26 ? String.fromCharCode(65 + layer) : `L${layer + 1}`}`);
      checks.append(label);
    }
    const row = document.createElement("div"); row.className = "appearance-row";
    const title = document.createElement("span"); title.textContent = layer < 26 ? `Layer ${String.fromCharCode(65 + layer)}` : `L${layer + 1}`;
    const symbol = document.createElement("select");
    const symbols = ["o", "d", "t", "s", "p", "h", "star", "+", "x", "t1", "t2", "t3"];
    const names = ["Circle", "Diamond", "Triangle", "Square", "Pentagon", "Hexagon", "Star", "Plus", "Cross", "Down triangle", "Right triangle", "Left triangle"];
    symbols.forEach((value, i) => symbol.add(new Option(names[i], value)));
    for (let number = 1; number <= Math.max(12, metadata.layers); number++) {
      symbol.add(new Option(`Numbered circle ${number}`, `number:${number}`));
    }
    symbol.value = state.symbols[layer];
    symbol.addEventListener("change", () => {
      if (state.symbols.some((existing, index) => index !== layer && existing === symbol.value)) {
        symbol.value = state.symbols[layer];
        setStatus("Each layer needs a unique marker symbol");
        return;
      }
      state.symbols[layer] = symbol.value; draw();
    });
    const size = document.createElement("input"); size.type = "number"; size.min = "25"; size.max = "400"; size.step = "25";
    size.value = String(Math.round((state.sizes[layer] || 1) * 100)); size.title = "Marker size %";
    size.addEventListener("change", () => { state.sizes[layer] = Math.min(4, Math.max(.25, Number(size.value) / 100)); draw(); });
    row.append(title, symbol, size); appearance.append(row);
  }
}
async function loadMetadata(reset = true, supplied = null) {
  const result = supplied || await request("metadata", crystalParameters());
  applyMetadata(reset, result);
}
function applyMetadata(reset, result) {
  metadata = result;
  state.lattice = result.lattice; state.axis = result.axis;
  if (result.homophase !== false) { state.lattice2 = state.axis2 = null; state.ratio = 1; }
  else { state.lattice2 = result.lattice2; state.axis2 = result.axis2; state.ratio = result.scale; }
  if (reset) {
    state.angle = result.default_angle;
    state.visibleLayers = allGrainLayers();
    state.symbols = result.symbols;
    state.sizes = Array(result.layers).fill(1);
  }
  $("angle-slider").max = $("angle-number").max = String(result.max_angle);
  syncCrystalControls();
  rebuildPreset(); rebuildLayers(); updateSummary(); renderRequest();
}
function resetSelections() {
  invalidateAnalyses();
  state.boundary = []; state.atoms = []; state.manual = [];
  state.manualLocalCutoff = null; state.manualFit = null; state.manualOriginal = null;
  state.nearCell = null;
  state.deformations = identity(); state.translations = [[0, 0], [0, 0]];
  state.grainDisplacements = [[], []]; state.translationCorners = [];
  resetTranslationEditor();
  state.mode = "idle"; $("manual-info").dataset.count = "";
  $("vector-annotation").hidden = true; $("strain-info").classList.add("hidden");
}
function requestedCrystal() {
  const crystal = {lattice: $("structure").value,
    axis: $("axis").value === "custom" ? $("custom-axis").value : $("axis").value};
  if ($("heterophase").checked) {
    const ratio = Number($("lattice-ratio").value);
    if (!(Number.isFinite(ratio) && ratio >= .001 && ratio <= 1000))
      throw new Error("a₀(G2)/a₀(G1) must be between 0.001 and 1000");
    Object.assign(crystal, {lattice2: $("structure2").value,
      axis2: $("axis2").value === "custom" ? $("custom-axis2").value : $("axis2").value, ratio});
  }
  return crystal;
}
function syncCrystalControls() {
  const heterophase = metadata?.homophase === false;
  // A geometry change can finish while the user edits the next field (its blur
  // started the change); never overwrite the focused control's pending input.
  const set = (id, value) => { if ($(id) !== document.activeElement) $(id).value = value; };
  // The box stays checked over an unchanged G2 copy; it only reveals G2's controls.
  if (heterophase) $("heterophase").checked = true;
  $("grain2-controls").classList.toggle("hidden", !$("heterophase").checked);
  const grains = [[state.lattice, state.axis, ""], [state.lattice2 ?? state.lattice, state.axis2 ?? state.axis, "2"]];
  for (const [lattice, axis, suffix] of grains) {
    set(`structure${suffix}`, lattice);
    const known = ["100","110","111","112"].includes(axis);
    set(`axis${suffix}`, known ? axis : "custom");
    $(`custom-axis${suffix}-row`).classList.toggle("hidden", $(`axis${suffix}`).value !== "custom");
    if (!known) set(`custom-axis${suffix}`, axis);
  }
  set("lattice-constant", state.a0); set("lattice-ratio", state.ratio);
}
async function changeGeometry() {
  const generation = ++geometryGeneration;
  invalidateAnalyses();
  try {
    const crystal = requestedCrystal();
    const next = await request("metadata", crystal);
    if (generation !== geometryGeneration) return;
    state.lattice = next.lattice; state.axis = next.axis;
    state.lattice2 = next.lattice2; state.axis2 = next.axis2;
    state.ratio = next.homophase ? 1 : next.scale;
    resetSelections();
    await loadMetadata(true, next);
  } catch (error) { if (generation === geometryGeneration) fail(error); }
}
function changeAngle(value) {
  const angle = Number(value);
  if (!Number.isFinite(angle) || angle < 0 || angle > metadata.max_angle) return fail(new Error(`Angle must be 0–${metadata.max_angle}°`));
  const preset = metadata.presets.find(p => Math.abs(p.angle - angle) <= (metadata.angle_snap_tolerance ?? .006));
  setPhysicalAngle(preset?.angle ?? angle);
}
function setPhysicalAngle(angle, boundary = []) {
  prepareAnglePreview();
  geometryGeneration++;
  state.angle = angle; resetSelections();
  state.boundary = boundary;
  if (anglePreview) anglePreview.signature = JSON.stringify(currentRenderParameters());
  rebuildPreset(); updateSummary(); scheduleDraw();
  if (angleSliderDragging) { setStatus("Rotating grains…"); return; }
  renderRequest();
}
function beginAngleDrag(event) {
  if (angleSliderDragging || event.button > 0 || event.isPrimary === false) return;
  prepareAnglePreview();
  if (anglePreview) anglePreview.signature = JSON.stringify(currentRenderParameters());
  angleSliderDragging = true;
  angleDragFinished = {pointerId: event.pointerId};
  angleDragFinished.promise = new Promise(resolve => { angleDragFinished.resolve = resolve; });
  clearTimeout(renderTimer); renderGeneration++; renderPending?.finish();
  postToWorker({type: "cancel", action: "render"});
  scheduleDraw(); updateSummary();
}
function releaseAngleDrag() {
  if (!angleSliderDragging) return false;
  angleSliderDragging = false;
  angleDragFinished.resolve();
  return true;
}
function finishAngleDrag(event) {
  if (event?.pointerId !== undefined && event.pointerId !== angleDragFinished?.pointerId) return;
  if (!releaseAngleDrag()) return;
  renderRequest();
}
function setMode(mode) {
  if (mode === "cell" && state.manualFit) return setStatus("Restore the local structure before editing cell vertices.");
  invalidateAnalyses();
  const previous = state.mode;
  state.mode = state.mode === mode ? "idle" : mode;
  if (state.mode === "boundary") {
    state.boundary = []; $("gb-mode").value = "pick"; updateBoundaryMode();
    if (state.manual.length === 4 && $("count-visible").checked) countManual();
  }
  if (state.mode === "vector") { state.atoms = []; $("vector-annotation").hidden = true; }
  if (state.mode === "cell") { state.manual = []; state.manualLocalCutoff = null; $("manual-info").dataset.count = ""; }
  if (state.mode === "translate") {
    clearTranslationSelection(false); state.mode = "translate"; setTranslationInputs([0, 0]);
  } else if (previous === "translate") clearTranslationSelection(false);
  for (const [id, value] of [["pick-gb","boundary"],["pick-vector","vector"],["pick-cell","cell"],["pick-translation","translate"]]) {
    $(id).classList.toggle("selected", state.mode === value);
  }
  draw(); updateSummary();
  setStatus(({idle:"Ready · choose an interaction tool",guide:"Click a visible atom or any point to place the guides · Esc cancels",boundary:"Pick B1, then B2 on visible atoms",vector:"Pick P1, then P2 on visible atoms",cell:"Pick four same-layer CSL or near-pair markers",translate:"Drag a rectangle or click two opposite corners · Esc cancels · all axial layers will move"})[state.mode]);
}
function hasGrainDisplacements() {
  return state.grainDisplacements.some(operations => operations.length);
}
function uniformStrainBlocked() {
  if (hasGrainDisplacements()) return true;
  if (state.manualFit) return false;
  if (state.nearCell) return true;
  return state.deformations.some(f => f.some((row, i) => row.some((value, j) => Math.abs(value - (i === j ? 1 : 0)) > 1e-12))) ||
    state.translations.some(delta => delta.some(value => Math.abs(value) > 1e-12));
}
function translationBounds(corners = state.translationCorners) {
  if (corners.length !== 2) return null;
  const [a, b] = corners;
  return [Math.min(a[0], b[0]), Math.max(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[1], b[1])];
}
function translationGrain() { return Number($("translation-grain").value) === 1 ? 1 : 0; }
function wholeGrainOffset(operations) {
  // Compensated sums retain small shifts in imported large-coordinate histories.
  return [0, 1].map(axis => {
    let sum = 0, correction = 0;
    for (const operation of operations) {
      if (operation.bounds !== null) continue;
      const value = operation.delta[axis], next = sum + value;
      correction += Math.abs(sum) >= Math.abs(value) ? (sum - next) + value : (value - next) + sum;
      sum = next;
    }
    return sum + correction;
  });
}
function setTranslationInputs(target) {
  $("translation-dx").value = String(target[0]); $("translation-dy").value = String(target[1]);
  if (translationVector) {
    const length = target[0] * translationVector[0] + target[1] * translationVector[1];
    if (Math.hypot(target[0] - length * translationVector[0], target[1] - length * translationVector[1]) > 1e-10 * Math.max(1, Math.hypot(...target)))
      translationVector = null;
    else $("translation-vector-length").value = String(length);
  }
  $("translation-vector-length").disabled = !translationVector;
}
function clearTranslationSelection(refresh = true) {
  state.translationCorners = []; translationSelection = null; translationPreview = null;
  if (translationPointer) pointerStart = undefined;
  translationPointer = undefined;
  if (state.mode === "translate") state.mode = "idle";
  if (refresh) {
    setTranslationInputs(wholeGrainOffset(state.grainDisplacements[translationGrain()]));
    draw(); updateTranslationControls();
  }
}
function resetTranslationEditor() {
  clearTranslationSelection(false); translationUndo = [[], []]; translationVector = null;
  $("translation-vector-length").value = "0";
  setTranslationInputs(wholeGrainOffset(state.grainDisplacements[translationGrain()]));
}
function completeTranslationSelection(a, b) {
  const bounds = translationBounds([a, b]);
  if (!bounds.every(value => Number.isFinite(value) && Math.abs(value) <= 1e8) ||
      bounds[1] - bounds[0] < 1e-8 || bounds[3] - bounds[2] < 1e-8) {
    setStatus("Choose opposite corners with nonzero width and height within ±1e8 a₀."); return false;
  }
  const grain = translationGrain();
  translationSelection = {grain, baseHistory:clone(state.grainDisplacements[grain]), bounds, target:[0, 0]};
  state.translationCorners = [a, b]; translationPreview = null; state.mode = "idle";
  setTranslationInputs([0, 0]); draw(); updateSummary();
  setStatus("Rectangle selected. Set an absolute shift or use a measured vector, then Set rectangle shift.");
  return true;
}
function useTranslationVector() {
  if (state.atoms.length !== 2 || !currentPattern()) return setStatus("Measure a vector with P1 and P2 first.");
  const delta = state.atoms[1].position.map((value, axis) => value - state.atoms[0].position[axis]);
  const length = Math.hypot(...delta);
  if (!Number.isFinite(length) || length <= 0 || length > 1e8)
    return setStatus("The measured vector needs a nonzero in-plane length of at most 1e8 a₀.");
  translationVector = delta.map(value => value / length);
  setTranslationInputs(delta); $("translation-vector-length").value = String(length);
  setStatus("Copied P1 → P2 in the physical plot plane. Adjust its length, then set the shift.");
}
function updateTranslationVectorLength() {
  if (!translationVector) return;
  const raw = $("translation-vector-length").value;
  const length = raw.trim() === "" ? NaN : Number(raw);
  if (!Number.isFinite(length) || Math.abs(length) > 1e8) {
    setStatus("Vector length must be finite and within ±1e8 a₀. Negative values reverse the direction.");
    // Invalid input must never silently apply the previously valid vector.
    $("translation-dx").value = ""; $("translation-dy").value = ""; return;
  }
  setTranslationInputs(translationVector.map(value => value * length));
}
function updateTranslationControls() {
  const grain = translationGrain();
  const counts = state.grainDisplacements.map(operations => operations.length);
  $("undo-translation").textContent = `Undo G${grain + 1} move`;
  $("undo-translation").disabled = !counts[grain] && !translationUndo[grain].length;
  $("reset-translations").disabled = !hasGrainDisplacements();
  $("translate-whole").disabled = angleSliderDragging;
  $("translate-region").disabled = !translationBounds() || state.mode === "translate" || angleSliderDragging;
  $("clear-translation").disabled = !state.translationCorners.length && state.mode !== "translate";
  $("translation-use-vector").disabled = state.atoms.length !== 2 || !currentPattern();
  $("translation-vector-length").disabled = !translationVector;
  $("pick-translation").classList.toggle("selected", state.mode === "translate");
  canvas.style.cursor = state.mode === "translate" ? "crosshair" : "";
  const bounds = translationBounds();
  const lines = [`G1 moves: ${counts[0]} · G2 moves: ${counts[1]}`];
  lines.push(`G${grain + 1} whole-grain shift: (${wholeGrainOffset(state.grainDisplacements[grain]).join(", ")}) a₀`);
  if (bounds) lines.push(`Rectangle: x ${bounds[0].toFixed(4)}…${bounds[1].toFixed(4)}, y ${bounds[2].toFixed(4)}…${bounds[3].toFixed(4)} a₀`);
  if (translationSelection) lines.push(`Rectangle shift from its initial position: (${translationSelection.target.join(", ")}) a₀`);
  else if (state.mode === "translate") lines.push(state.translationCorners.length ? "Move to preview, then click the opposite corner. Esc cancels." : "Drag a rectangle or click its first corner. Esc cancels.");
  if (hasGrainDisplacements()) lines.push("Reset moves to use uniform-strain fitting.");
  else if (uniformStrainBlocked()) lines.push("A prior strained/translated base remains. Change the angle or lattice to reset it before periodic strain analysis.");
  $("translation-info").textContent = lines.join("\n");
}
function invalidateMovedGeometry() {
  invalidateAnalyses(); geometryGeneration++;
  anglePreview = undefined;
  state.atoms = []; state.manual = [];
  state.manualLocalCutoff = null; state.manualFit = null; state.manualOriginal = null;
  state.nearCell = null;
  translationPreview = null; translationPointer = undefined; state.mode = "idle";
  // Manual moves compose after the current uniform F/t. Preserve that
  // physical baseline even after discarding its old fitted-cell metadata.
  $("manual-info").dataset.count = "";
  $("vector-annotation").hidden = true;
  $("vector-readout").textContent = "";
  $("strain-info").classList.add("hidden");
  updateSummary(); renderRequest();
}
function translateGrain(local = false) {
  if (angleSliderDragging) return setStatus("Release the angle slider before moving atoms.");
  const grain = Number($("translation-grain").value);
  const target = [$("translation-dx").value, $("translation-dy").value].map(value => value.trim() === "" ? NaN : Number(value));
  if (![0, 1].includes(grain) || !target.every(value => Number.isFinite(value) && Math.abs(value) <= 1e8))
    return setStatus("Choose G1 or G2 and finite Shift x / y values between −1e8 and 1e8 a₀.");
  const bounds = local ? translationSelection?.bounds || translationBounds() : null;
  if (local && (!bounds || !(bounds[0] < bounds[1] && bounds[2] < bounds[3]) || !bounds.every(value => Number.isFinite(value) && Math.abs(value) <= 1e8)))
    return setStatus("Select a rectangle with nonzero width and height within ±1e8 a₀.");
  if (local && translationSelection && translationSelection.grain !== grain)
    return setStatus("Select a new rectangle for this grain.");
  const current = state.grainDisplacements[grain];
  const selection = local ? translationSelection || {grain, baseHistory:clone(current), bounds, target:[0, 0]} : null;
  const delta = local ? target : target.map((value, axis) => value - wholeGrainOffset(current)[axis]);
  if (delta.some(value => !Number.isFinite(value) || Math.abs(value) > 1e8))
    return setStatus("This change exceeds ±1e8 a₀ in one move. Use an intermediate shift first.");
  const next = clone(local ? selection.baseHistory : current);
  if (delta.some(value => value !== 0)) next.push({delta, bounds});
  if (next.length > 64) return setStatus("A grain can have at most 64 moves. Undo or reset moves first.");
  if (JSON.stringify(next) === JSON.stringify(current)) {
    if (!local) { clearTranslationSelection(false); draw(); updateTranslationControls(); }
    return setStatus("This absolute shift is already applied.");
  }
  translationUndo[grain].push({history:clone(current), selection:clone(translationSelection),
    after:JSON.stringify(next), target:translationSelection ? [...translationSelection.target] : wholeGrainOffset(current)});
  if (translationUndo[grain].length > 128) translationUndo[grain].shift();
  state.grainDisplacements[grain] = next;
  if (local) {
    translationSelection = {...selection, target:[...target]};
    state.translationCorners = [[bounds[0] + target[0], bounds[2] + target[1]], [bounds[1] + target[0], bounds[3] + target[1]]];
  } else clearTranslationSelection(false);
  invalidateMovedGeometry();
  setStatus(`G${grain + 1} ${local ? "rectangle" : "whole grain"} shift set to (${target.join(", ")}) a₀ across all axial layers`);
}
function undoGrainTranslation() {
  const grain = translationGrain(), previous = translationUndo[grain].at(-1);
  clearTranslationSelection(false);
  if (previous && previous.after === JSON.stringify(state.grainDisplacements[grain])) {
    translationUndo[grain].pop(); state.grainDisplacements[grain] = clone(previous.history);
    translationSelection = clone(previous.selection);
    if (translationSelection) {
      const {bounds:b, target:t} = translationSelection;
      state.translationCorners = [[b[0] + t[0], b[2] + t[1]], [b[1] + t[0], b[3] + t[1]]];
    }
    setTranslationInputs(previous.target);
  } else {
    translationUndo[grain] = [];
    if (!state.grainDisplacements[grain].length) return;
    state.grainDisplacements[grain].pop();
    setTranslationInputs(wholeGrainOffset(state.grainDisplacements[grain]));
  }
  invalidateMovedGeometry();
  setStatus(`Undid the last G${grain + 1} move`);
}
function resetGrainTranslations() {
  if (!hasGrainDisplacements()) return;
  state.grainDisplacements = [[], []]; invalidateMovedGeometry();
  resetTranslationEditor(); updateTranslationControls();
  setStatus("Both grains restored to their positions before manual moves");
}
function nearestAtom(x, y) {
  if (!currentPattern()) return null;
  let bestGrain = -1, bestIndex = -1, distance = Infinity;
  const visible = visibleData();
  for (let grain = 0; grain < 2; grain++) {
    const atoms = visible.atoms[grain];
    for (let index = 0; index < atoms.count; index++) {
      const d = Math.hypot(atoms.x[index] - x, atoms.y[index] - y);
      if (d < distance) { distance = d; bestGrain = grain; bestIndex = atoms.indices[index]; }
    }
  }
  if (distance > 14 || bestGrain < 0) return null;
  const flat = visible.atoms[bestGrain].rows.flat, offset = bestIndex * 6;
  return {position: [flat[offset], flat[offset + 1]], grain: bestGrain, layer: flat[offset + 2],
    half_indices: [flat[offset + 3], flat[offset + 4], flat[offset + 5]]};
}
function nearestCommon(x, y) {
  if (!currentPattern()) return null;
  let bestSource = null, bestIndex = -1, distance = Infinity;
  const tiedLayers = new Set(), visible = visibleData(), csl = visible.cslMarkers;
  // Ties compare each grain's layer: "G1 layer/G2 layer" for different grains.
  const pairKey = (layer, partners, row) => partners ? `${layer}/${partners[row]}` : layer;
  for (let index = 0; index < csl.count; index++) {
    const row = csl.indices[index];
    const layer = pairKey(csl.rows.flat[row * 3 + 2], pattern.coincidence_partners, row);
    const d = Math.hypot(csl.x[index] - x, csl.y[index] - y);
    if (d < distance - 1e-6) {
      distance = d; tiedLayers.clear(); tiedLayers.add(layer);
      bestSource = "CSL"; bestIndex = row;
    } else if (Math.abs(d - distance) < 1e-6) tiedLayers.add(layer);
  }
  const local = visible.localMarkers, flat = local.rows.flat, t = visible.transform, r = t.rect;
  for (let index = 0; index < local.count; index++) {
    const row = local.indices[index], offset = row * 5;
    const layer = pairKey(flat[offset + 4], pattern.local_partners, row);
    const mx = (flat[offset] + flat[offset + 2]) / 2, my = (flat[offset + 1] + flat[offset + 3]) / 2;
    const sx = t.ox + (t.cosine * mx - t.sine * my - t.cx) * r.width / t.width;
    const sy = t.oy - (t.sine * mx + t.cosine * my - t.cy) * r.height / t.height;
    const d = Math.hypot(sx - x, sy - y);
    if (d < distance - 1e-6) {
      distance = d; tiedLayers.clear(); tiedLayers.add(layer);
      bestSource = "local"; bestIndex = row;
    } else if (Math.abs(d - distance) < 1e-6) tiedLayers.add(layer);
  }
  if (distance > 15 || bestIndex < 0) return null;
  if (tiedLayers.size > 1) return {ambiguous: true};
  const withLayer2 = (candidate, partners) =>
    partners ? {...candidate, layer2: partners[bestIndex]} : candidate;
  if (bestSource === "CSL") {
    const offset = bestIndex * 3, common = csl.rows.flat;
    return withLayer2({position: [common[offset], common[offset + 1]], layer: common[offset + 2], source: "CSL"},
      pattern.coincidence_partners);
  }
  const offset = bestIndex * 5;
  return withLayer2({position: [(flat[offset] + flat[offset + 2]) / 2, (flat[offset + 1] + flat[offset + 3]) / 2],
    endpoints: [[flat[offset], flat[offset + 1]], [flat[offset + 2], flat[offset + 3]]],
    layer: flat[offset + 4], source: "local"}, pattern.local_partners);
}
function resolveCommon(candidate) {
  if (candidate.endpoints) return candidate;
  const endpoints = [];
  for (let grain = 0; grain < 2; grain++) {
    let best = -1, distance = Infinity;
    const rows = visibleData().atoms[grain].rows, flat = rows.flat;
    for (let index = 0; index < rows.length; index++) {
      const offset = index * 6;
      if (flat[offset + 2] !== (grain ? vertexLayer2(candidate) : candidate.layer)) continue;
      const d = Math.hypot(flat[offset] - candidate.position[0], flat[offset + 1] - candidate.position[1]);
      if (d < distance) { distance = d; best = offset; }
    }
    if (distance > 1e-5) throw new Error("The CSL marker's atoms are unavailable. Recalculate the view.");
    endpoints.push([flat[best], flat[best + 1]]);
  }
  return {...candidate, endpoints};
}
function manualPolygons() {
  return [0, 1].map(g => state.manual.map(v => v.endpoints[g]));
}
function invalidateAnalyses() {
  analysisGeneration++;
  if ($("completion-dialog").open) $("completion-dialog").close();
}
function analysisInputs(kind) {
  const geometry = {angle:state.angle, ...crystalParameters(),
    grain_displacements:state.grainDisplacements, custom_base:uniformStrainBlocked()};
  if (kind === "vector") return {...geometry, atoms:state.atoms,
    axial_repeat:state.axialRepeat, deformations:state.deformations};
  if (kind === "count") return {...geometry, polygons:manualPolygons(),
    deformations:state.deformations, translations:state.translations,
    layer:manualLayers(), boundary:state.boundary,
    use_boundary:$("count-visible").checked, region_states:state.regions};
  if (kind === "complete" || kind === "fit") return {...geometry, polygons:manualPolygons(),
    layer:manualLayers(), percent:Number($("manual-strain").value),
    rotation:Number($("manual-rotation").value)};
  // Import replaces the whole workspace, so protect newer user edits to it.
  if (kind === "import") return [sessionState(), sessionSettings(), state.center, state.scale];
  throw new Error(`Unknown analysis: ${kind}`);
}
function analysisSignature(kind) {
  return JSON.stringify(analysisInputs(kind));
}
function beginAnalysis(kind) {
  const number = (analysisRequests.get(kind) || 0) + 1;
  analysisRequests.set(kind, number);
  const inputs = clone(analysisInputs(kind));
  return {kind, number, generation:analysisGeneration, inputs, signature:JSON.stringify(inputs)};
}
function analysisCurrent(token) {
  return token.generation === analysisGeneration && analysisRequests.get(token.kind) === token.number &&
    token.signature === analysisSignature(token.kind);
}
async function countManual({preserveVertices = false} = {}) {
  if (state.manual.length !== 4) return;
  const token = beginAnalysis("count");
  try {
    const result = await request("count", token.inputs);
    if (!analysisCurrent(token)) return;
    const layers = [state.manual[0].layer, vertexLayer2(state.manual[0])];
    const lines = [];
    for (const grain of [0,1]) {
      const layer = layers[grain];
      const inside = result.interior[grain][layer], boundary = result.boundary[grain][layer];
      if (result.half_open_available?.[grain] && result.half_open) {
        lines.push(`G${grain+1}: ${result.half_open[grain][layer]} half-open atom count`);
        if (result.half_open_edges && result.half_open_corners)
          lines.push(`  ${inside} interior + ${result.half_open_edges[grain][layer]} edge + ${result.half_open_corners[grain][layer]} corner`);
        lines.push(`  ${inside+boundary} closed-outline atom instances (${boundary} on boundary).`);
      } else {
        lines.push(`G${grain+1}: ${inside+boundary} atoms in the closed polygon = ${inside} interior + ${boundary} boundary`);
        lines.push(result.half_open_available?.[grain] === false
          ? "  Not a parallelogram; half-open parallelogram count is unavailable."
          : "  Half-open count unavailable.");
      }
    }
    lines.push(`Areas: ${result.areas.map(a => a.toFixed(4)).join(" / ")} a₀²`);
    lines.push("Only the picked layer is counted; crystal periodicity is not inferred from shape.");
    const text = lines.join("\n");
    $("manual-info").dataset.count = text;
    updateSummary(); setStatus("Manual cell counted");
  } catch (error) {
    if (!analysisCurrent(token)) return;
    if (state.manualFit || preserveVertices) {
      // Counting is independent of a valid fit or transferred symmetry cell.
      $("manual-info").dataset.count = "Count unavailable.";
    } else {
      state.manual.pop();
      state.mode = "cell";
    }
    draw(); updateSummary(); fail(error);
  }
}
async function selectAt(x, y) {
  if (state.mode === "guide") {
    if (!currentPattern()) return setStatus("Wait for the current atom positions before placing guides.");
    const r = plotRect();
    if (x < r.left || x > r.left + r.width || y < r.top || y > r.top + r.height) return;
    state.guides.anchor = nearestAtom(x, y)?.position ?? modelFromScreen(x, y);
    setMode("idle");
    return;
  }
  if (state.mode === "translate") {
    if (!currentPattern()) return setStatus("Wait for the current atom positions before selecting a rectangle.");
    const r = plotRect();
    if (x < r.left || x > r.left + r.width || y < r.top || y > r.top + r.height) return;
    const point = modelFromScreen(x, y);
    if (state.translationCorners.length === 1) {
      completeTranslationSelection(state.translationCorners[0], point); return;
    }
    state.translationCorners = [point]; translationPreview = null;
    draw(); updateSummary();
    setStatus("Move to preview the rectangle, then click the opposite corner. Esc cancels.");
    return;
  }
  if (state.mode === "cell" && state.manual.length >= 4) {
    state.mode = "idle"; updateSummary(); return;
  }
  if (state.mode === "boundary") {
    const atom = nearestAtom(x, y); if (!atom) return setStatus("Click a visible atom for the boundary point");
    if (state.boundary.length && Math.hypot(...atom.position.map((x, i) => x-state.boundary[0][i])) < 1e-10)
      return setStatus("Pick a different projected position for B2.");
    state.boundary.push(atom.position);
    if (state.boundary.length === 2) {
      state.mode = "idle";
      if (state.manual.length === 4 && $("count-visible").checked) countManual();
    }
    draw(); updateSummary(); setStatus(state.boundary.length === 2 ? "Boundary selected" : "Pick B2");
  } else if (state.mode === "vector") {
    const atom = nearestAtom(x, y); if (!atom) return setStatus("Click a visible atom for the vector point");
    state.atoms.push(atom);
    if (state.atoms.length === 2) { state.mode = "idle"; await updateVector(); }
    draw(); updateSummary();
  } else if (state.mode === "cell") {
    let candidate = nearestCommon(x, y);
    if (!candidate) return setStatus("Click a gold CSL or purple near-pair marker");
    if (candidate.ambiguous) return setStatus("Overlapping layers: isolate one layer before picking this marker");
    if (state.manual.length && (candidate.layer !== state.manual[0].layer ||
        vertexLayer2(candidate) !== vertexLayer2(state.manual[0]))) return setStatus("Choose the same axial layer for all vertices");
    if (state.manual.some(v => Math.hypot(v.position[0] - candidate.position[0], v.position[1] - candidate.position[1]) < 1e-8)) return setStatus("Choose a different vertex");
    try { candidate = resolveCommon(candidate); } catch (error) { return fail(error); }
    state.manual.push(candidate);
    if (candidate.source === "local") state.manualLocalCutoff = Number($("local-distance").value);
    if (state.manual.length === 4) { state.mode = "idle"; await countManual(); }
    draw(); updateSummary();
  }
}
async function updateVector() {
  if (state.atoms.length !== 2) return;
  const token = beginAnalysis("vector");
  const pending = {signature:token.signature, settled:false};
  pending.promise = new Promise(resolve => {pending.finish = () => {pending.settled=true; resolve();};});
  vectorPending = pending;
  vectorReading = undefined;
  $("vector-annotation").hidden = true;
  try {
    const result = await request("vector", token.inputs);
    if (!analysisCurrent(token)) return;
    // The bridge writes the same lines as the desktop app; full and in-plane
    // components are listed separately when P1 and P2 differ in height.
    vectorReading = {signature:token.signature, lines:result.lines ?? [],
      displacement:result.displacement, crossGrain:Boolean(result.cross_grain)};
    renderVectorReadout();
    $("vector-annotation").hidden = false;
    positionVectorAnnotation();
    setStatus("Vector measured");
  } catch (error) {
    if (analysisCurrent(token)) {pending.error=error; fail(error);}
  } finally {pending.finish();}
}
function vectorReadoutLines() {
  if (!vectorReading) return [];
  // Grain-tagged lines follow the current grain colors; the rest keep the panel color.
  const lines = vectorReading.lines.map(line => ({text:line.text,
    color:line.grain === 0 || line.grain === 1 ? state.colors[line.grain] : null}));
  if (vectorReading.crossGrain && vectorReading.displacement) {
    const [dx, dy] = rotate(vectorReading.displacement.slice(0, 2), state.displayRotation);
    lines.push({text:`View Δxy/a₀ = (${dx.toFixed(4)}, ${dy.toFixed(4)})`, color:null});
  }
  return lines;
}
function renderVectorReadout() {
  const lines = vectorReadoutLines();
  $("vector-readout").replaceChildren(...lines.map((line, index) => {
    const span = document.createElement("span");
    span.textContent = index + 1 < lines.length ? `${line.text}\n` : line.text;
    if (line.color) span.style.color = line.color;
    return span;
  }));
}
function refreshVectorReadout() {
  if (!$("vector-annotation").hidden) renderVectorReadout();
}

async function waitForCurrentVector() {
  while (state.atoms.length === 2) {
    const signature = analysisSignature("vector");
    if (vectorReading?.signature === signature) return;
    if (vectorPending?.signature === signature && vectorPending.error) throw vectorPending.error;
    if (!vectorPending || vectorPending.signature !== signature || vectorPending.settled) updateVector();
    const pending = vectorPending;
    await pending.promise;
    if (pending !== vectorPending || signature !== analysisSignature("vector")) continue;
    if (pending.error) throw pending.error;
  }
}

function fitPoints(points) {
  if (!points.length) return;
  const xs = points.map(p => rotate(p, state.displayRotation)[0]);
  const ys = points.map(p => rotate(p, state.displayRotation)[1]);
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  state.center = [(minX + maxX) / 2, (minY + maxY) / 2];
  const r = plotRect();
  const width = Math.max(1, (maxX - minX) * 1.35, (maxY - minY) * 1.35 * r.width / r.height);
  state.scale = Math.max(.1, Math.min(5, width / 12));
  $("field-slider").value = String(state.scale);
  viewSize(); renderRequest(); updateSummary();
  return points.every(inView);
}
async function completeManual() {
  if (uniformStrainBlocked()) return setStatus("Reset grain moves and any prior strained base before completing a periodic cell.");
  if (![2, 3].includes(state.manual.length)) return;
  const token = beginAnalysis("complete");
  try {
    const candidates = await request("complete", token.inputs);
    if (!analysisCurrent(token)) return;
    if (!candidates.length) return setStatus("No compatible completion was found");
    const holder = $("completion-options"); holder.replaceChildren();
    candidates.forEach((c, index) => {
      const label = document.createElement("label"); label.className = "candidate";
      const radio = document.createElement("input"); radio.type = "radio"; radio.name = "completion";
      radio.value = String(index); radio.checked = index === 0 && c.strain !== null;
      radio.disabled = c.strain === null;
      const caption = document.createElement("span");
      caption.textContent = ` ${c.description} · ${c.atoms.join("/")} layer cells`;
      const detail = document.createElement("small");
      detail.textContent = c.error || `Maximum principal strain ${(c.strain * 100).toFixed(5)}%`;
      label.append(radio, caption, detail); holder.append(label);
    });
    const dialog = $("completion-dialog"); dialog.showModal();
    $("completion-accept").onclick = async () => {
      if (!analysisCurrent(token)) { dialog.close(); return; }
      const selected = holder.querySelector('input[name="completion"]:checked');
      if (!selected) return;
      const c = candidates[Number(selected.value)], oldCount = state.manual.length;
      for (let i = oldCount; i < 4; i++) {
        const endpoints = [c.vertices[0][i], c.vertices[1][i]];
        const midpoint = endpoints[0].map((v, j) => (v + endpoints[1][j]) / 2);
        const source = Math.hypot(endpoints[0][0] - endpoints[1][0], endpoints[0][1] - endpoints[1][1]) <= 1e-6 ? "CSL" : c.source;
        state.manual.push({position: midpoint, endpoints, layer: state.manual[0].layer,
          ...(state.manual[0].layer2 === undefined ? {} : {layer2: state.manual[0].layer2}), source});
      }
      state.mode = "idle";
      dialog.close(); await countManual(); draw(); updateSummary();
    };
  } catch (error) { if (analysisCurrent(token)) fail(error); }
}
async function toggleSelectedStrain() {
  if (uniformStrainBlocked()) return setStatus("Reset grain moves and any prior strained base before applying uniform strain.");
  if (state.manualFit) {
    invalidateAnalyses();
    state.manual = state.manualOriginal;
    state.manualOriginal = null; state.manualFit = null;
    state.boundary = []; state.atoms = []; $("vector-annotation").hidden = true;
    state.deformations = identity(); state.translations = [[0, 0], [0, 0]];
    resetTranslationEditor();
    state.nearCell = null; $("strain-info").classList.add("hidden");
    updateSummary(); renderRequest(); await countManual();
    setStatus("Original local structure restored");
    return;
  }
  if (state.manual.length !== 4 || !state.manual.some(v => v.source !== "CSL")) return;
  const token = beginAnalysis("fit");
  try {
    const fit = await request("fit_selected", token.inputs);
    if (!analysisCurrent(token)) return;
    invalidateAnalyses();
    state.manualOriginal = clone(state.manual);
    state.manualFit = fit; state.nearCell = fit.cell;
    state.boundary = []; state.atoms = []; $("vector-annotation").hidden = true;
    state.deformations = [fit.cell.f1, fit.cell.f2];
    state.translations = fit.translations;
    resetTranslationEditor();
    state.manual = state.manual.map((v, i) => {
      const endpoints = [fit.vertices[0][i], fit.vertices[1][i]];
      return {position: endpoints[0].map((x, j) => (x + endpoints[1][j]) / 2),
              endpoints, layer: v.layer, ...(v.layer2 === undefined ? {} : {layer2: v.layer2}), source: "CSL"};
    });
    $("strain-info").classList.remove("hidden");
    $("strain-info").textContent = fit.readout || `Applied selected-cell strain\nMax principal strain: ${(fit.cell.max_strain * 100).toFixed(6)}%`;
    updateSummary(); renderRequest(); await countManual();
  } catch (error) { if (analysisCurrent(token)) fail(error); }
}
function downloadBlob(blob, name) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a"); anchor.href = url; anchor.download = name;
  document.body.append(anchor); anchor.click(); anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}
function svgMarker(x, y, radius, symbol, stroke, fill, lineWidth = 1.25) {
  // Record the same marker() commands used by Canvas. Keep each marker in
  // its own context so numbered glyphs cannot leak text or fill styles.
  const number = value => String(Number(value.toFixed(6)));
  const parts = [], elements = [];
  let circle, pathFill;
  const context = {
    beginPath() { parts.length = 0; circle = undefined; pathFill = "none"; },
    moveTo(px, py) { parts.push(`M${number(px)} ${number(py)}`); },
    lineTo(px, py) { parts.push(`L${number(px)} ${number(py)}`); },
    closePath() { parts.push("Z"); },
    // Atom circles always use a complete arc, including numbered circles.
    arc(cx, cy, r) { circle = `circle cx="${number(cx)}" cy="${number(cy)}" r="${number(r)}"`; },
    fill() { pathFill = this.fillStyle; },
    stroke() {
      const shape = circle || `path d="${parts.join(" ")}"`;
      elements.push(`<${shape} fill="${escapeHtml(pathFill)}" stroke="${escapeHtml(this.strokeStyle)}" stroke-width="${number(this.lineWidth)}"/>`);
    },
    save() {}, restore() {},
    fillText(text, px, py) {
      elements.push(`<text x="${number(px)}" y="${number(py)}" text-anchor="middle" dominant-baseline="central" style="font:${escapeHtml(this.font)}" fill="${escapeHtml(this.fillStyle)}">${escapeHtml(text)}</text>`);
    },
  };
  marker(context, x, y, radius, symbol, stroke, fill, lineWidth);
  return elements.join("");
}
function atomsSVG(background = true) {
  const {width, height} = canvasMetrics || refreshCanvasMetrics();
  const r = plotRect(), visible = currentPattern() ? visibleData() : null;
  if (!visible) throw new Error("Wait for the current atom pattern before exporting.");
  const elements = [
    '<?xml version="1.0" encoding="UTF-8"?>',
    `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">`,
    `<defs><clipPath id="plot-clip"><rect x="${r.left}" y="${r.top}" width="${r.width}" height="${r.height}"/></clipPath></defs>`,
  ];
  if (background) elements.push('<rect width="100%" height="100%" fill="#ffffff"/>');
  elements.push('<g clip-path="url(#plot-clip)">');
  for (let grain = 0; grain < 2; grain++) {
    const atoms = visible.atoms[grain];
    elements.push(`<g data-grain="${grain + 1}">`);
    for (let index = 0; index < atoms.count; index++) {
      const layer = atoms.rows.flat[atoms.indices[index] * 6 + 2];
      const radius = Math.max(2, Math.min(8, 4.5 * (state.sizes[layer] || 1) / Math.sqrt(state.scale)));
      elements.push(svgMarker(atoms.x[index], atoms.y[index], radius, state.symbols[layer],
        grain === 0 ? "#2e6799" : state.colors[1], grain === 0 ? state.colors[0] : null));
    }
    elements.push("</g>");
  }
  elements.push("</g></svg>");
  return elements.join("\n");
}
async function exportSVG() {
  try {
    for (;;) {
      await waitForCurrentRender();
      viewSize();
      if (currentPattern() && coveredView(renderCoverage)) break;
    }
    // Flush pending display changes exactly as PNG export does.
    draw();
    const svg = atomsSVG($("clean-background").checked);
    downloadBlob(new Blob([svg], {type: "image/svg+xml;charset=utf-8"}), "dichromatic-atoms.svg");
  } catch (error) { fail(error); }
}
async function exportPNG() {
  try {
  for (;;) {
    await waitForCurrentRender();
    if (!$("clean-png").checked) await waitForCurrentVector();
    viewSize();
    if (currentPattern() && coveredView(renderCoverage) &&
        ($("clean-png").checked || state.atoms.length !== 2 || vectorReading?.signature === analysisSignature("vector"))) break;
  }
  // A download can precede the animation frame queued by the latest input.
  draw();
  const clean = $("clean-png").checked;
  const copy = document.createElement("canvas"); copy.width = canvas.width; copy.height = canvas.height;
  const context = copy.getContext("2d");
  context.setTransform(canvas.width / canvas.clientWidth, 0, 0, canvas.height / canvas.clientHeight, 0, 0);
  if (clean) {
    if ($("clean-background").checked) {
      context.fillStyle = "#ffffff"; context.fillRect(0, 0, canvas.clientWidth, canvas.clientHeight);
    }
    drawAtoms(context, true);
  } else {
    context.drawImage(canvas, 0, 0, canvas.clientWidth, canvas.clientHeight);
    context.fillStyle = "#17212b"; context.textAlign = "center"; context.font = "13px Arial";
    context.fillText($("plot-title").textContent, canvas.clientWidth / 2, 17);
    context.textAlign = "left";
    drawPlotLegend(context);
    if (!$("vector-annotation").hidden && vectorReading) {
      const lines = vectorReadoutLines();
      const lowerEdge = state.referenceAxes && pattern?.reference_axes && metadata?.reference_labels
        ? referenceAxesBounds(plotRect()).top - 10 : canvas.clientHeight - 42;
      const x = 48, y = lowerEdge - lines.length * 15 - 5;
      context.font = "11px monospace";
      const measure = text => context.measureText?.(text)?.width ?? text.length * 6.6;
      const width = Math.max(410, ...lines.map(line => measure(line.text) + 12));
      context.fillStyle = "#fffffff0"; context.fillRect(x - 6, y - 15, width, lines.length * 15 + 20);
      lines.forEach((line, i) => {
        context.fillStyle = line.color || "#293b59";
        context.fillText(line.text, x, y + i * 15);
      });
    }
  }
  copy.toBlob(blob => {
    if (blob) downloadBlob(blob, clean ? "dichromatic-atoms.png" : "dichromatic-pattern.png");
    else fail(new Error("PNG export failed. Try a smaller view."));
  });
  } catch (error) { fail(error); }
}
function sessionState() {
  return {
    lattice: state.lattice, axis: state.axis, angle: state.angle, a0: state.a0,
    lattice2: state.lattice2, axis2: state.axis2, ratio: state.ratio,
    guides: state.guides, mode: state.mode === "guide" ? "idle" : state.mode, display_rotation: state.displayRotation,
    reference_axes: state.referenceAxes, colors: state.colors, symbols: state.symbols,
    sizes: state.sizes, selected_layer: -1,
    visible_layers: state.visibleLayers.map(set => Array.from(set).sort((a, b) => a - b)),
    boundary: state.boundary, gb_max_index: state.gbMaxIndex, atoms: state.atoms, manual: state.manual,
    gb_max_length: state.gbMaxLength, gb_tolerance: state.gbTolerance,
    manual_local_cutoff: state.manualFit ? null : state.manualLocalCutoff,
    manual_unstrained_cutoff: state.manualFit ? state.manualLocalCutoff : null,
    axial_repeat: state.axialRepeat,
    near_enabled: state.nearEnabled,
    near_cell: state.nearCell, deformations: state.deformations,
    translations: state.translations, grain_displacements: state.grainDisplacements, manual_fit: state.manualFit,
    manual_original: state.manualOriginal,
  };
}
function sessionSettings() {
  return {
    region_states: state.regions, manual_visible: $("count-visible").checked,
    show_common_cell: state.showCell,
    local_distance: Number($("local-distance").value),
    manual_strain_percent: Number($("manual-strain").value),
    manual_rotation_deg: Number($("manual-rotation").value),
  };
}
async function saveSession() {
  try {
    viewSize();
    const result = await request("save_session", {
      state: sessionState(), settings: sessionSettings(),
      view_range: [state.center[0] - state.width / 2, state.center[0] + state.width / 2,
                   state.center[1] - state.height / 2, state.center[1] + state.height / 2],
    });
    const binary = atob(result), bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    downloadBlob(new Blob([bytes], {type:"application/zip"}), "dichromatic-map.dmap");
    setStatus("Session saved with numerical CSV tables");
  } catch (error) { fail(error); }
}
async function importSession(file) {
  if (!file) return;
  invalidateAnalyses(); geometryGeneration++;
  const token = beginAnalysis("import");
  try {
    const dataUrl = await new Promise((resolve, reject) => {
      const reader = new FileReader(); reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(reader.error); reader.readAsDataURL(file);
    });
    const loaded = await request("load_session", {bytes: dataUrl.split(",")[1]});
    if (!analysisCurrent(token)) return;
    const raw = loaded.state, p = raw.parameters;
    const crystal = {lattice:p.lattice, axis:p.axis};
    if (p.lattice2 !== null) crystal.lattice2 = p.lattice2;
    if (p.axis2 !== null) crystal.axis2 = p.axis2;
    if (p.lattice_ratio !== 1) crystal.ratio = p.lattice_ratio;
    const nextMetadata = await request("metadata", crystal);
    if (!analysisCurrent(token)) return;
    const view = importedView(loaded.view_range, raw.display_rotation_deg);
    state.lattice = p.lattice; state.axis = p.axis; state.angle = p.angle_deg;
    state.a0 = p.lattice_constant; state.mode = raw.interaction_mode;
    state.ratio = nextMetadata.homophase ? 1 : nextMetadata.scale;
    $("heterophase").checked = !nextMetadata.homophase;
    state.displayRotation = raw.display_rotation_deg; state.referenceAxes = raw.show_reference_axes;
    state.guides = raw.guides ?? defaultGuides();
    state.colors = raw.grain_colors; state.symbols = raw.layer_symbols;
    state.sizes = raw.layer_size_scales;
    state.visibleLayers = raw.visible_grain_layers.map(layers => new Set(layers));
    state.boundary = raw.selected_points; state.gbMaxIndex = raw.gb_max_index ?? 12;
    state.gbMaxLength = raw.gb_max_length ?? 150; state.gbTolerance = raw.gb_tolerance ?? .1;
    gbPeriod = null;
    for (const panel of experiments) panel.clear();
    clearBoundaryPreview(); gbIndex = null;
    state.atoms = raw.selected_atoms.map(a => ({position:a.position, grain:a.grain_index, layer:a.layer, half_indices:a.half_indices}));
    const vertices = list => (list || []).map(v => ({position:v.position, layer:v.layer, source:v.source, endpoints:v.grain_positions,
      ...(nextMetadata.homophase ? {} : {layer2:v.second_layer})}));
    state.manual = vertices(raw.manual_vertices);
    state.manualOriginal = raw.manual_unstrained_vertices === null ? null : vertices(raw.manual_unstrained_vertices);
    state.manualFit = raw.manual_strain_fit;
    // The cutoff describes the original near pairs, not the aligned CSL
    // vertices. Older browser files may also store it with the latter.
    state.manualLocalCutoff = state.manualFit
      ? raw.manual_unstrained_cutoff ?? raw.manual_local_cutoff
      : raw.manual_local_cutoff;
    state.axialRepeat = raw.axial_repeat;
    state.nearEnabled = raw.near_enabled;
    state.nearCell = raw.near_cell;
    state.deformations = raw.deformations; state.translations = raw.translations;
    state.grainDisplacements = clone(raw.grain_displacements || [[], []]); state.translationCorners = [];
    resetTranslationEditor();
    state.regions = loaded.settings.region_states; state.showCell = loaded.settings.show_common_cell;
    state.center = view.center; state.scale = view.scale;
    state.width = view.width; state.height = view.height;
    $("vector-annotation").hidden = true;
    $("vector-readout").textContent = "";
    $("manual-info").dataset.count = "";
    $("strain-info").classList.toggle("hidden", !state.manualFit);
    $("strain-info").textContent = state.manualFit ? state.manualFit.readout || "Imported selected-cell strain" : "";
    applyMetadata(false, nextMetadata);
    $("g1-color").value = state.colors[0]; $("g2-color").value = state.colors[1];
    $("reference-axes").checked = state.referenceAxes;
    $("show-cell").checked = state.showCell;
    $("count-visible").checked = loaded.settings.manual_visible;
    $("local-distance").value = loaded.settings.local_distance;
    $("manual-strain").value = loaded.settings.manual_strain_percent;
    $("manual-rotation").value = loaded.settings.manual_rotation_deg;
    $("axial-repeat").value = state.axialRepeat;
    $("field-slider").value = state.scale;
    document.querySelectorAll("[data-region]").forEach(input => input.checked = state.regions[Number(input.dataset.region)]);
    rebuildPreset(); rebuildLayers(); updateSummary(); renderRequest();
    if (state.atoms.length === 2) updateVector();
    if (state.manual.length === 4) countManual();
    setStatus("Session imported");
  } catch (error) { if (analysisCurrent(token)) fail(error); }
  finally { $("session-file").value = ""; }
}

function importedView(range, rotation) {
  const plot = refreshCanvasMetrics().plot;
  const center = [(range[0]+range[1])/2,(range[2]+range[3])/2];
  const aspect = plot.width/plot.height;
  // The rounded midpoint can be asymmetric at large coordinates. Fit its
  // actual distance to each boundary, rather than only the original span.
  const required = Math.max(1.2, 2*Math.max(center[0]-range[0],range[1]-center[0]),
    2*Math.max(center[1]-range[2],range[3]-center[1])*aspect);
  const measure = width => {
    const scale = width/12;
    return {center,scale,width:12*scale,height:12*scale*plot.height/plot.width};
  };
  const contains = view => center[0]-view.width/2 <= range[0] && center[0]+view.width/2 >= range[1] &&
    center[1]-view.height/2 <= range[2] && center[1]+view.height/2 >= range[3];
  let view = measure(Math.min(60, required*(1+8*Number.EPSILON)));
  if (!contains(view)) {
    const slack = 8*Number.EPSILON*Math.max(required,Math.abs(center[0]),Math.abs(center[1])*aspect);
    view = measure(Math.min(60, view.width+slack));
  }
  const dimensions = renderDimensions(view.width, view.height, rotation);
  if (!contains(view) || dimensions.width > 150 || dimensions.height > 150)
    throw new Error("The saved view exceeds the browser view range. Open it in the desktop app and save a smaller view.");
  return view;
}

for (const suffix of ["", "2"]) {
  $(`structure${suffix}`).addEventListener("change", changeGeometry);
  $(`axis${suffix}`).addEventListener("change", () => {
    $(`custom-axis${suffix}-row`).classList.toggle("hidden", $(`axis${suffix}`).value !== "custom");
    if ($(`axis${suffix}`).value !== "custom") changeGeometry();
  });
  $(`apply-axis${suffix}`).addEventListener("click", changeGeometry);
  $(`custom-axis${suffix}`).addEventListener("keydown", e => { if (e.key === "Enter") changeGeometry(); });
}
$("heterophase").addEventListener("change", () => {
  // Checking only reveals G2's controls, which start as a copy of G1.
  $("grain2-controls").classList.toggle("hidden", !$("heterophase").checked);
  if ($("heterophase").checked) syncCrystalControls();
  else if (!sameCrystal(requestedCrystal())) changeGeometry();
});
$("lattice-ratio").addEventListener("change", changeGeometry);
$("preset").addEventListener("change", () => { if ($("preset").value) changeAngle($("preset").value); });
$("angle-number").addEventListener("change", () => changeAngle($("angle-number").value));
$("angle-slider").addEventListener("input", () => changeAngle($("angle-slider").value));
$("angle-slider").addEventListener("pointerdown", beginAngleDrag);
$("angle-slider").addEventListener("change", finishAngleDrag);
$("angle-slider").addEventListener("lostpointercapture", finishAngleDrag);
window.addEventListener("pointerup", finishAngleDrag);
window.addEventListener("pointercancel", finishAngleDrag);
window.addEventListener("blur", finishAngleDrag);
function rotationChanged(value) {
  state.displayRotation = Number(value); updateSummary(); refreshVectorReadout(); scheduleDraw(); renderRequest();
}
$("rotation-number").addEventListener("change", () => rotationChanged($("rotation-number").value));
$("rotation-slider").addEventListener("input", () => rotationChanged($("rotation-slider").value));
$("rotation-reset").addEventListener("click", () => rotationChanged(0));
const mainTabs = [...document.querySelectorAll("[data-main-tab]")];
mainTabs.forEach((button, index) => {
  button.addEventListener("click", () => {
    for (const tab of mainTabs) {
      const active = tab === button;
      tab.classList.toggle("active", active);
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
      $(tab.dataset.mainTab + "-tab").classList.toggle("hidden", !active);
    }
  });
  button.addEventListener("keydown", event => {
    if (event.ctrlKey || event.altKey || event.metaKey || event.isComposing) return;
    const count = mainTabs.length;
    const target = {ArrowRight:(index+1)%count, ArrowLeft:(index+count-1)%count, Home:0, End:count-1}[event.key];
    if (target === undefined) return;
    event.preventDefault();
    mainTabs[target].focus();
    mainTabs[target].click();
  });
});
document.querySelectorAll("[data-view-tab]").forEach(button => button.addEventListener("click", () => {
  document.querySelectorAll("[data-view-tab]").forEach(b => b.classList.toggle("active", b === button));
  for (const name of ["view","performance","appearance"]) $(name + "-tab").classList.toggle("hidden", name !== button.dataset.viewTab);
}));
$("all-layers").addEventListener("click", () => {
  state.visibleLayers = allGrainLayers();
  rebuildLayers(); draw(); updateSummary(); setStatus("All layers visible");
});
$("no-layers").addEventListener("click", () => {
  state.visibleLayers = [new Set(),new Set()]; rebuildLayers(); draw(); updateSummary(); setStatus("Layers hidden");
});
$("show-cell").addEventListener("change", () => { state.showCell = $("show-cell").checked; draw(); });
$("fit-cell").addEventListener("click", () => {
  const cell = state.nearCell || (currentPattern() ? pattern?.exact_cell : null);
  if (cell) fitPoints(cellCorners(cell));
});
$("pick-gb").addEventListener("click", () => setMode("boundary"));
$("pick-vector").addEventListener("click", () => setMode("vector"));
$("pick-cell").addEventListener("click", () => setMode("cell"));
$("axial-repeat").addEventListener("change", () => {
  const input = $("axial-repeat"), text = input.value.trim(), value = Number(text);
  if (!text || !Number.isInteger(value) || value < -4 || value > 4) {
    input.value = String(state.axialRepeat);
    setStatus("Axial repeat must be an integer between -4 and 4"); return;
  }
  state.axialRepeat = value; updateVector();
});
document.querySelectorAll("[data-region]").forEach(input => input.addEventListener("change", () => {
  state.regions[Number(input.dataset.region)] = input.checked;
  draw(); updateSummary(); setStatus("GB side visibility updated"); if (state.manual.length === 4) countManual();
}));
function regionPreset(values) {
  state.regions = values;
  document.querySelectorAll("[data-region]").forEach(input => input.checked = values[Number(input.dataset.region)]);
  draw(); updateSummary(); setStatus("GB side visibility updated"); if (state.manual.length === 4) countManual();
}
$("show-all-sides").addEventListener("click", () => regionPreset([true,true,true,true]));
$("sides-one").addEventListener("click", () => regionPreset([true,false,false,true]));
$("sides-two").addEventListener("click", () => regionPreset([false,true,true,false]));
$("field-slider").addEventListener("input", () => {
  state.scale = Number($("field-slider").value); viewSize(); updateSummary(); scheduleDraw(); renderRequest();
});
document.querySelectorAll("[data-scale]").forEach(button => button.addEventListener("click", () => {
  state.scale = Number(button.dataset.scale); $("field-slider").value = state.scale;
  updateSummary(); renderRequest();
}));
function centerView() { state.center = [0,0]; renderRequest(); draw(); }
$("center-view").addEventListener("click", centerView);
$("fit-view").addEventListener("click", centerView);
$("zoom-in").addEventListener("click", () => { state.scale = Math.max(.1,state.scale / 1.25); $("field-slider").value = state.scale; updateSummary(); renderRequest(); });
$("zoom-out").addEventListener("click", () => { state.scale = Math.min(5,state.scale * 1.25); $("field-slider").value = state.scale; updateSummary(); renderRequest(); });
// A GB is stored as two analysis coordinates. Indexed candidates and
// previews are derived overlays and must never modify either grain.
function boundaryGeometry() {
  return {...crystalParameters(), angle:state.angle, deformations:state.deformations};
}
function boundaryOptionsInput() {
  const mode = $("gb-mode").value;
  const data = {...boundaryGeometry(), mode};
  if (mode === "plane") {
    data.grain = Number($("gb-grain").value);
    data.plane = $("gb-plane").value.trim();
  } else if (mode === "families") {
    data.family1 = $("gb-first").value.trim();
    data.family2 = $("gb-second").value.trim();
  } else if (mode === "inclination") {
    const value = $("gb-inclination").value.trim();
    data.inclination = value ? Number(value) : null;
  }
  return data;
}
function clearBoundaryPreview() {
  gbPreview = null;
  $("gb-choices").classList.add("hidden");
  $("gb-follows").classList.add("hidden");
  $("gb-alignment").classList.add("hidden");
  $("gb-align").disabled = true;
  $("gb-align-info").textContent = "";
  $("gb-apply").disabled = true;
  $("gb-message").textContent = "";
}
function updateBoundaryMode() {
  clearBoundaryPreview();
  const mode = $("gb-mode").value;
  $("gb-pick-hint").classList.toggle("hidden", mode !== "pick");
  $("gb-define").classList.toggle("hidden", mode === "pick");
  for (const name of ["plane", "inclination", "families"])
    $("gb-from-" + name).classList.toggle("hidden", name !== mode);
  scheduleDraw();
}
function currentBoundaryOption() {
  if (!gbPreview?.options || gbPreview.key !== JSON.stringify(boundaryOptionsInput())) return null;
  return gbPreview.options[Number($("gb-solution").value)];
}
function boundaryDirection(option) {
  const follow = $("gb-follow").value;
  return gbPreview.mode === "families" && follow !== "middle" ? option.vectors[Number(follow)] : option.middle;
}
function boundaryError(error) {
  return error.message.trim().split("\n").at(-1).replace(/^ValueError: /, "");
}
async function previewBoundary(alignedPlanes = null) {
  clearBoundaryPreview();
  scheduleDraw();
  const input = boundaryOptionsInput();
  if (input.mode === "inclination" && !Number.isFinite(input.inclination)) {
    $("gb-message").textContent = "Enter a finite inclination in degrees."; return;
  }
  const preview = {key:JSON.stringify(input), mode:input.mode, grain:input.grain};
  gbPreview = preview;
  $("gb-message").textContent = "Checking plane traces…";
  try {
    const options = await request("boundary_options", input);
    if (gbPreview !== preview || preview.key !== JSON.stringify(boundaryOptionsInput())) return;
    if (!options.length) {
      $("gb-message").textContent = "No compatible trace. Check each family's view axis."; return;
    }
    // Aligning changes the signed gaps, so the pair can move in the sorted list.
    const selected = alignedPlanes ? options.findIndex(o =>
      o.planes[0] === alignedPlanes[0] && o.planes[1] === alignedPlanes[1]) : 0;
    if (selected < 0) {
      $("gb-message").textContent = "GB applied. Preview again to choose another pair."; return;
    }
    preview.applied = !!alignedPlanes;
    preview.options = options;
    $("gb-solution").replaceChildren(...options.map((o, i) => new Option(o.label, String(i))));
    $("gb-solution").value = String(selected);
    $("gb-choices").classList.remove("hidden");
    $("gb-follows").classList.toggle("hidden", input.mode !== "families");
    $("gb-apply").disabled = false;
    $("gb-message").textContent = preview.applied ? "Pair aligned and GB applied." :
      `${options.length} solution${options.length === 1 ? "" : "s"} · preview only`;
    updateBoundaryAlignment();
    draw();
  } catch (error) {
    if (gbPreview === preview && preview.key === JSON.stringify(boundaryOptionsInput()))
      $("gb-message").textContent = (alignedPlanes ? "GB applied. " : "") + boundaryError(error);
  }
}
function lineThroughB1([dx, dy]) {
  const [x, y] = state.boundary[0] || [0, 0];
  return [[x, y], [x+dx, y+dy]];
}
function applyBoundary(vector) {
  state.boundary = lineThroughB1(vector);
  gbPreview.applied = true;
  $("gb-message").textContent = "GB applied. Choose another solution to preview it.";
  setMode("idle");
  if (state.manual.length === 4 && $("count-visible").checked) countManual();
  setStatus("Boundary applied · B2 marks the direction");
}
function alignmentBlocker(target) {
  if (!Number.isFinite(target?.angle) || !target.vector)
    return target?.reason || "Alignment unavailable for this pair.";
  if (target.angle === state.angle) return "";
  if (hasGrainDisplacements() || state.translations.some(d => d.some(x => x !== 0)))
    return "Restore translations before changing θ.";
  if (state.manualFit || state.nearCell || uniformStrainBlocked())
    return "Restore unstrained lattices before changing θ.";
  return "";
}
function updateBoundaryAlignment() {
  const option = gbPreview?.mode === "families" ? currentBoundaryOption() : null;
  const target = option?.alignment;
  const reason = alignmentBlocker(target);
  $("gb-alignment").classList.toggle("hidden", !option);
  $("gb-align").disabled = !!reason;
  const info = $("gb-align-info");
  let note = Number.isFinite(target?.angle) ? `Target θ = ${target.angle.toFixed(8)}°. ` : "";
  if (reason) note += reason;
  else if (target.angle === state.angle) note += "The two traces already coincide.";
  else {
    note += "Changes the misorientation to align the two traces.";
    if (state.atoms.length || state.manual.length) note += " Clears measurements and manual cell selections.";
  }
  if (info.textContent !== note) info.textContent = note;
  return reason ? null : option;
}
function alignBoundaryPair() {
  const option = updateBoundaryAlignment();
  if (!option) return;
  const {angle, vector} = option.alignment;
  if (angle === state.angle) return applyBoundary(vector);
  // A crystallographic target must bypass manual angle snapping and rounding.
  setPhysicalAngle(angle, lineThroughB1(vector));
  return previewBoundary(option.planes);
}
function updateBoundaryIndex() {
  if ($("gb-max-index") !== document.activeElement) $("gb-max-index").value = String(state.gbMaxIndex);
  if (gbPreview && gbPreview.key !== JSON.stringify(boundaryOptionsInput())) clearBoundaryPreview();
  if (gbPreview?.options) updateBoundaryAlignment();
  if (state.boundary.length !== 2 || workerFailure) {
    gbIndex = null;
    $("gb-traces").classList.add("hidden");
    return;
  }
  const input = {...boundaryGeometry(), boundary:state.boundary, max_index:state.gbMaxIndex};
  const key = JSON.stringify(input);
  if (gbIndex?.key === key) return;
  const index = {key};
  gbIndex = index;
  $("gb-index").textContent = "Indexing boundary…";
  $("gb-traces").classList.add("hidden");
  request("index_boundary", input).then(result => {
    if (gbIndex !== index) return;
    index.result = result;
    $("gb-index").textContent = result.summary;
    for (const [grain, {candidates}] of result.grains.entries()) {
      const select = $("gb-trace-" + grain);
      select.replaceChildren(new Option("Off",""), ...candidates.map((c, i) => new Option(c.label, String(i))));
      select.value = "";
      select.disabled = !candidates.length;
    }
    $("gb-traces").classList.remove("hidden");
    scheduleDraw();
  }).catch(error => {
    if (gbIndex === index) $("gb-index").textContent = boundaryError(error);
  });
}
function boundaryTraces() {
  const guides = [];
  const option = currentBoundaryOption();
  if (option && !gbPreview.applied) {
    option.planes.forEach((plane, i) => {
      const grain = gbPreview.grain ?? i;
      guides.push({grain, vector:option.vectors[i], label:`G${grain+1} ${plane}`});
    });
    guides.push({vector:boundaryDirection(option), label:"GB preview", preview:true});
  } else if (gbIndex?.result && state.boundary.length === 2) {
    for (const [grain, {candidates}] of gbIndex.result.grains.entries()) {
      const candidate = candidates[$("gb-trace-" + grain).value];
      if (candidate) guides.push({grain, vector:candidate.vector, label:`G${grain+1} ${candidate.plane}`});
    }
  }
  return traceLines(guides, state.boundary[0] || [0,0]);
}
$("gb-mode").addEventListener("change", updateBoundaryMode);
for (const id of ["gb-grain","gb-plane","gb-inclination","gb-first","gb-second"]) {
  $(id).addEventListener("input", () => { clearBoundaryPreview(); scheduleDraw(); });
}
$("gb-preview").addEventListener("click", () => previewBoundary());
$("gb-apply").addEventListener("click", () => {
  const option = currentBoundaryOption();
  if (option) applyBoundary(boundaryDirection(option));
});
$("gb-align").addEventListener("click", alignBoundaryPair);
for (const id of ["gb-solution", "gb-follow"]) $(id).addEventListener("change", () => {
  if (gbPreview?.options) {
    gbPreview.applied = false;
    updateBoundaryAlignment();
    $("gb-message").textContent = `${gbPreview.options.length} solutions · preview only`;
    draw();
  }
});
for (const grain of [0,1]) $("gb-trace-" + grain).addEventListener("change", () => {
  if (gbPreview && !gbPreview.applied) clearBoundaryPreview();
  draw();
});
$("gb-max-index").addEventListener("change", () => {
  const n = Number($("gb-max-index").value);
  if (!Number.isInteger(n) || n < 1 || n > 48) {
    $("gb-max-index").value = String(state.gbMaxIndex);
    return setStatus("Use an integer index bound from 1 to 48.");
  }
  state.gbMaxIndex = n;
  updateBoundaryIndex(); draw();
});
function periodInput() {
  return {...boundaryGeometry(), boundary:state.boundary, grain_displacements:state.grainDisplacements,
    translations:state.translations, max_length:state.gbMaxLength, tolerance:state.gbTolerance};
}
function updatePeriodicity() {
  for (const [id, field] of [["gb-max-length","gbMaxLength"],["gb-tolerance","gbTolerance"]]) {
    if ($(id) !== document.activeElement) $(id).value = String(state[field]);
  }
  const regional = state.grainDisplacements.some(ops => ops.some(move => move.bounds != null));
  const blocked = workerFailure ? "Restart the engine to analyze the GB."
    : regional ? "Undo regional moves before analyzing GB periodicity."
    : state.boundary.length !== 2 ? "Define a GB first." : "";
  if (gbPeriod && (blocked || gbPeriod.key !== JSON.stringify(periodInput()))) {
    gbPeriod = null; scheduleDraw();
  }
  const count = gbPeriod?.result?.matches.length || 0;
  $("gb-analyze").disabled = !!blocked || !!gbPeriod?.pending;
  $("gb-csv").disabled = count === 0;
  $("gb-matches").classList.toggle("hidden", count === 0);
  $("gb-curve-panel").classList.toggle("hidden", !gbPeriod?.plot);
  $("gb-period-status").textContent = blocked || gbPeriod?.fitHint || gbPeriod?.message || "Ready to analyze the current GB.";
  for (const panel of experiments) panel.update();
}
async function analyzePeriodicity() {
  if ($("gb-analyze").disabled) return;
  const input = periodInput();
  const period = {key:JSON.stringify(input), pending:true, message:"Searching for layer-preserving repeats…"};
  gbPeriod = period; updatePeriodicity(); scheduleDraw();
  try {
    const result = await request("recurrence", input);
    if (gbPeriod !== period) return;
    period.plot = new window.DichromaticPeriodPlot(result, input.tolerance);
    period.result = result;
    const count = result.matches.length;
    period.message = count ? `${count} ${count === 1 ? "minimum" : "minima"} within tolerance · shortest first`
      : "No minima within tolerance. Increase max length or tolerance.";
    $("gb-match").replaceChildren(...result.matches.map((row, i) => new Option(row.label, String(i))));
    $("gb-match").value = "0";
    selectPeriodMatch();
  } catch (error) {
    period.message = boundaryError(error);
  } finally {
    period.pending = false;
    if (gbPeriod === period) { updatePeriodicity(); drawPeriodPlot(); }
  }
}
function currentPeriodMatch() {
  if (!gbPeriod?.result || gbPeriod.key !== JSON.stringify(periodInput())) return null;
  return gbPeriod.result.matches[Number($("gb-match").value)];
}
function selectPeriodMatch() {
  const m = currentPeriodMatch();
  if (!m) return;
  gbPeriod.fitHint = "";
  $("gb-period-status").textContent = gbPeriod.message;
  if (!gbPeriod.plot.inRange(m.length)) gbPeriod.plot.focus(m.length);
  for (const panel of experiments) panel.update();
  $("gb-period-detail").textContent = m.summary;
  scheduleDraw();
}
function repeatPoints() {
  const match = currentPeriodMatch();
  if (!match) return [];
  const origin = state.boundary[0];
  const ideal = gbPeriod.result.tangent.map(t => t * match.length);
  return [origin, ...[match.v1, match.v2, ideal].map(v => v.map((x, i) => x + origin[i]))];
}
function drawRepeatVectors(context) {
  // Nested line widths and head sizes keep coincident vectors visible.
  const [start, ...ends] = repeatPoints().map(screen);
  if (!start) return;
  context.save();
  const colors = [...state.colors, "#17212b"], dashes = [[], [8,6], [2,4]];
  ends.forEach(([x,y], i) => {
    context.strokeStyle = colors[i]; context.lineWidth = [6,4,2][i];
    context.setLineDash(dashes[i]);
    context.beginPath(); context.moveTo(...start); context.lineTo(x,y); context.stroke();
    const dx = x-start[0], dy = y-start[1], length = Math.hypot(dx,dy);
    if (length < 1e-5) return;
    const size = Math.min([17,12,7][i], length*(.65-.15*i));
    const u = size*dx/length, v = size*dy/length;
    context.beginPath(); context.moveTo(x,y);
    context.lineTo(x-u-v*.45,y-v+u*.45); context.lineTo(x-u+v*.45,y-v-u*.45);
    context.closePath(); context.fillStyle = colors[i]; context.fill();
  });
  context.restore();
}
for (const [id, field, min, max] of [["gb-max-length","gbMaxLength",1,1000],["gb-tolerance","gbTolerance",0,.5]]) {
  $(id).addEventListener("input", () => {
    const value = Number($(id).value);
    if ($(id).value && value >= min && value <= max) state[field] = value;
    else gbPeriod = null;
    updatePeriodicity(); scheduleDraw();
  });
  $(id).addEventListener("change", () => {
    const value = Number($(id).value);
    if (!$(id).value || !(value >= min && value <= max)) {
      $(id).value = String(state[field]);
      setStatus(`Enter a value from ${min} to ${max} a₀.`);
    }
  });
}
$("experimental-overlays").addEventListener("change", () => {
  scheduleDraw();
  drawPeriodPlot();
});
$("gb-analyze").addEventListener("click", analyzePeriodicity);
$("gb-match").addEventListener("change", () => { selectPeriodMatch(); drawPeriodPlot(); });
$("gb-vectors").addEventListener("change", scheduleDraw);
$("gb-fit").addEventListener("click", () => {
  const points = repeatPoints();
  if (!points.length) return;
  $("gb-vectors").checked = true;
  gbPeriod.fitHint = fitPoints(points) ? ""
    : "The repeat exceeds the 5× field. Some vector endpoints are outside the view.";
  updatePeriodicity();
});
$("gb-csv").addEventListener("click", () => {
  if (currentPeriodMatch())
    downloadBlob(new Blob([gbPeriod.result.csv], {type:"text/csv;charset=utf-8"}), "gb-periodicity.csv");
});
function drawPeriodPlot() {
  const plot = gbPeriod?.plot;
  if (!plot) return;
  $("gb-key-d1").style.borderColor = state.colors[0];
  $("gb-key-d2").style.borderColor = state.colors[1];
  plot.draw($("gb-curve"), state.colors, Number($("gb-match").value), devicePixelRatio || 1,
    {d1:$("gb-show-d1").checked, d2:$("gb-show-d2").checked, error:$("gb-show-e").checked,
     markers:$("experimental-overlays").checked ? experiments.flatMap(panel => panel.returnMarkers?.() || []) : []});
  $("gb-focus").disabled = !plot.result.matches.length;
  $("gb-zoom-in").disabled = plot.span <= plot.minimumSpan;
  $("gb-zoom-out").disabled = $("gb-reset").disabled = plot.span === plot.maximum;
  $("gb-pan").max = String(plot.maximum - plot.span);
  $("gb-pan").value = String(plot.start);
  $("gb-pan").classList.toggle("hidden", plot.span === plot.maximum);
  $("gb-curve-tip").textContent = plot.result.matches.length
    ? "Click a dot to select a minimum, then Focus to inspect nearby lengths."
    : "Zoom in with + and pan with the slider to inspect residuals above tolerance.";
}
for (const [id, factor] of [["gb-zoom-in", .5], ["gb-zoom-out", 2], ["gb-reset", Infinity]]) {
  $(id).addEventListener("click", () => {
    const plot = gbPeriod?.plot;
    if (!plot) return;
    const match = currentPeriodMatch();
    const center = match && plot.inRange(match.length) ? match.length : plot.start + plot.span/2;
    plot.focus(center, plot.span * factor);
    drawPeriodPlot();
  });
}
for (const id of ["gb-show-d1", "gb-show-d2", "gb-show-e"]) $(id).addEventListener("change", drawPeriodPlot);
$("gb-focus").addEventListener("click", () => {
  const match = currentPeriodMatch();
  if (!match) return;
  gbPeriod.plot.focusMatch(Number($("gb-match").value));
  drawPeriodPlot();
});
$("gb-pan").addEventListener("input", () => {
  const plot = gbPeriod?.plot;
  if (!plot) return;
  plot.start = Number($("gb-pan").value);
  drawPeriodPlot();
});
$("gb-curve").addEventListener("click", event => {
  const plot = gbPeriod?.plot;
  if (!plot) return;
  const rect = $("gb-curve").getBoundingClientRect();
  const index = plot.nearest(event.clientX - rect.left, event.clientY - rect.top);
  if (index < 0) return;
  $("gb-match").value = String(index);
  selectPeriodMatch(); drawPeriodPlot();
});
for (const id of ["experimental","gb-periodicity"]) $(id).addEventListener("toggle", drawPeriodPlot);
$("gb-curve-csv").addEventListener("click", () => {
  if (gbPeriod?.plot)
    downloadBlob(new Blob([gbPeriod.plot.csv()], {type:"text/csv;charset=utf-8"}), "gb-curve.csv");
});
function alignmentTargets() {
  const targets = new Map();
  if (state.guides.enabled && currentPattern()) {
    for (const {grain, plane, direction, vector} of selectedGuides(pattern.guides)) {
      targets.set(`G${grain + 1} ${plane} ${direction}`, vector);
    }
  }
  if (state.boundary.length === 2) {
    const [a, b] = state.boundary;
    const vector = [b[0] - a[0], b[1] - a[1]];
    if (Math.hypot(...vector) > 1e-10) targets.set("GB", vector);
  }
  return targets;
}
function updateAlignmentTargets() {
  const select = $("align-target"), targets = alignmentTargets();
  const labels = Array.from(targets.keys());
  const signature = JSON.stringify(labels);
  if (select.dataset.targets !== signature) {
    select.dataset.targets = signature;
    select.replaceChildren(...labels.map(label => new Option(label, label)));
    // Preserve a chosen trace across redraws, even while new atoms load.
    select.value = targets.has(select.dataset.preferred) ? select.dataset.preferred : labels[0] || "";
  }
  select.disabled = $("align-horizontal").disabled = $("align-vertical").disabled = !labels.length;
}
function alignView(targetDegrees) {
  const vector = alignmentTargets().get($("align-target").value);
  if (!vector) return;
  // Lines are unoriented. Choose the shortest turn, breaking ±90° ties
  // toward -90° even when the transformed coordinates carry roundoff.
  const current = state.displayRotation;
  const raw = targetDegrees - Math.atan2(vector[1], vector[0]) * 180 / Math.PI - current;
  const delta = raw - 180 * Math.floor((raw + 90 + 1e-10) / 180);
  state.center = rotate(state.center, delta);
  rotationChanged((current + delta + 540) % 360 - 180);
}
$("align-target").addEventListener("change", event => {
  event.target.dataset.preferred = event.target.value;
});
$("align-horizontal").addEventListener("click", () => alignView(0));
$("align-vertical").addEventListener("click", () => alignView(90));
const guideFamilies = ["100", "110", "111", "112"];
function updateGuideControls() {
  updateAlignmentTargets();
  const {enabled, label, anchor, families} = state.guides;
  $("show-guides").checked = enabled;
  $("guide-label").value = label;
  $("pick-guide").classList.toggle("selected", state.mode === "guide");
  $("guide-anchor").textContent = `Anchor (x, y) / a₀: (${anchor.map(x => x.toFixed(4)).join(", ")})`;
  const guides = currentPattern() ? pattern.guides : null;
  $("guide-hint").textContent = enabled && guides && !selectedGuides(guides).length
    ? "Select a family containing the view axis."
    : "Only planes containing each grain’s view axis are shown.";
  for (const grain of [0, 1]) {
    for (const family of guideFamilies) {
      const input = $(`guide-${grain}-${family}`);
      const available = !guides || guides.some(g => g.grain === grain && g.family === family);
      input.checked = families[grain].includes(family);
      input.title = available ? "" : "No plane of this family contains the view axis.";
      input.disabled = !available;
    }
  }
}
for (const grain of [0, 1]) {
  for (const family of guideFamilies) {
    const input = $(`guide-${grain}-${family}`);
    input.addEventListener("change", () => {
      const families = state.guides.families[grain];
      state.guides.families[grain] = guideFamilies.filter(f => f === family ? input.checked : families.includes(f));
      updateGuideControls(); draw();
    });
  }
}
$("show-guides").addEventListener("change", () => {
  state.guides.enabled = $("show-guides").checked;
  if (!state.guides.enabled && state.mode === "guide") setMode("idle");
  updateGuideControls(); draw();
});
$("guide-label").addEventListener("change", () => {
  state.guides.label = $("guide-label").value;
  draw();
});
$("pick-guide").addEventListener("click", () => {
  state.guides.enabled = true;
  setMode("guide");
});
$("guide-origin").addEventListener("click", () => {
  state.guides.anchor = [0, 0];
  if (state.mode === "guide") setMode("idle");
  updateGuideControls(); draw();
});
function setReferenceAxes(visible) {
  state.referenceAxes = visible;
  $("reference-axes").checked = visible;
  if (visible && window.matchMedia("(max-width: 820px)").matches) {
    $("vector-annotation").open = false;
  }
  draw();
}
$("reference-axes").addEventListener("change", () => setReferenceAxes($("reference-axes").checked));
$("reference-axes-toggle").addEventListener("click", () => setReferenceAxes(!state.referenceAxes));
for (const id of ["plot-legend-panel", "vector-annotation"]) {
  const panel = $(id);
  panel.addEventListener("click", event => {
    if (panel.open && !event.target.closest("summary")) panel.open = false;
  });
}
for (const grain of [0,1]) {
  const field = $("g" + (grain+1) + "-color");
  field.addEventListener("input", () => {
    state.colors[grain] = field.value; refreshVectorReadout(); scheduleDraw(); drawPeriodPlot();
  });
}
$("lattice-constant").addEventListener("change", () => {
  const value = Number($("lattice-constant").value);
  if (Number.isFinite(value) && value > 0) state.a0 = value;
  else { $("lattice-constant").value = state.a0; setStatus("Lattice constant must be positive"); }
});
$("reset-appearance").addEventListener("click", () => {
  state.colors = ["#1677d2","#e35d35"]; state.symbols = metadata.symbols;
  state.sizes = Array(metadata.layers).fill(1);
  $("g1-color").value = state.colors[0]; $("g2-color").value = state.colors[1];
  refreshVectorReadout(); rebuildLayers(); draw(); drawPeriodPlot();
});
$("restore-imported").addEventListener("click", () => {
  if (!state.nearCell || state.manualFit) return;
  resetSelections();
  updateSummary(); renderRequest();
});
$("near-toggle").addEventListener("click", () => {
  if (state.nearCell || state.manualFit) return;
  state.nearEnabled = !state.nearEnabled;
  if (!state.nearEnabled && state.manual.some(vertex => vertex.source === "local")) {
    invalidateAnalyses();
    state.manual = []; state.manualLocalCutoff = null;
    $("manual-info").dataset.count = "";
  }
  updateSummary(); renderRequest();
});
$("local-distance").addEventListener("change", () => { updatePeriodicity(); renderRequest(); });
$("undo-cell").addEventListener("click", () => {
  state.manual.pop(); state.manualFit = null; state.manualOriginal = null;
  if (!state.manual.some(v => v.source === "local")) state.manualLocalCutoff = null;
  $("manual-info").dataset.count = ""; draw(); updateSummary();
});
$("clear-cell").addEventListener("click", () => {
  state.manual = []; state.manualFit = null; state.manualOriginal = null; state.manualLocalCutoff = null;
  $("manual-info").dataset.count = ""; draw(); updateSummary();
});
$("fit-manual").addEventListener("click", () => fitPoints(state.manual.map(v => v.position)));
$("complete-cell").addEventListener("click", completeManual);
$("completion-cancel").addEventListener("click", () => $("completion-dialog").close());
$("count-visible").addEventListener("change", countManual);
$("apply-strain").addEventListener("click", toggleSelectedStrain);
$("export-png").addEventListener("click", exportPNG);
$("export-svg").addEventListener("click", exportSVG);
$("translation-grain").addEventListener("change", () => clearTranslationSelection());
$("translate-whole").addEventListener("click", () => translateGrain(false));
$("pick-translation").addEventListener("click", () => setMode("translate"));
$("translate-region").addEventListener("click", () => translateGrain(true));
$("clear-translation").addEventListener("click", () => clearTranslationSelection());
$("translation-use-vector").addEventListener("click", useTranslationVector);
$("translation-vector-length").addEventListener("input", updateTranslationVectorLength);
for (const id of ["translation-dx", "translation-dy"]) $(id).addEventListener("input", () => {
  translationVector = null; $("translation-vector-length").disabled = true;
});
$("undo-translation").addEventListener("click", undoGrainTranslation);
$("reset-translations").addEventListener("click", resetGrainTranslations);
$("retry-engine").addEventListener("click", retryEngine);
$("save-session").addEventListener("click", saveSession);
$("import-session").addEventListener("click", () => $("session-file").click());
$("session-file").addEventListener("change", () => importSession($("session-file").files[0]));

function canvasPoint(event) {
  const rect = canvas.getBoundingClientRect();
  return {x:event.clientX - rect.left, y:event.clientY - rect.top};
}
function startPan(pointerId, point) {
  pointerStart = {pointerId, x:point.x, y:point.y, center:[...state.center]};
  dragDistance = 0;
}
function startPinch() {
  if (translationPointer) {
    state.translationCorners = []; translationPreview = null; translationPointer = undefined;
    updateTranslationControls();
  }
  const [a, b] = Array.from(activePointers.values());
  const midpoint = {x:(a.x + b.x) / 2, y:(a.y + b.y) / 2};
  const r = plotRect();
  viewSize();
  pinchStart = {
    distance:Math.max(1, Math.hypot(a.x - b.x, a.y - b.y)),
    scale:state.scale,
    anchor:[state.center[0] + (midpoint.x - r.left - r.width / 2) * state.width / r.width,
            state.center[1] - (midpoint.y - r.top - r.height / 2) * state.height / r.height],
  };
  pointerStart = undefined;
  gestureWasPinch = true;
}
function updatePinch() {
  const [a, b] = Array.from(activePointers.values());
  const midpoint = {x:(a.x + b.x) / 2, y:(a.y + b.y) / 2};
  const distance = Math.max(1, Math.hypot(a.x - b.x, a.y - b.y));
  state.scale = Math.max(.1, Math.min(5, pinchStart.scale * pinchStart.distance / distance));
  viewSize();
  const r = plotRect();
  state.center = [pinchStart.anchor[0] - (midpoint.x - r.left - r.width / 2) * state.width / r.width,
                  pinchStart.anchor[1] + (midpoint.y - r.top - r.height / 2) * state.height / r.height];
  gestureNeedsRender = true;
  $("field-slider").value = String(state.scale);
  $("field-label").textContent = `${state.scale.toFixed(1)}×`;
  scheduleDraw();
}
function finishPointer(event, cancelled = false) {
  if (!activePointers.has(event.pointerId)) return;
  const point = canvasPoint(event);
  if (translationPointer?.pointerId === event.pointerId && activePointers.size === 1) {
    const selection = translationPointer;
    activePointers.delete(event.pointerId); translationPointer = undefined; pointerStart = undefined;
    translationPreview = null;
    if (cancelled) state.translationCorners = selection.beforeCorners;
    else if (selection.dragged) {
      if (!completeTranslationSelection(selection.anchor, translationModelPoint(point)))
        state.translationCorners = selection.beforeCorners;
    } else selectAt(point.x, point.y);
    scheduleDraw(); updateTranslationControls(); return;
  }
  const wasPan = pointerStart?.pointerId === event.pointerId;
  activePointers.delete(event.pointerId);
  pinchStart = undefined;
  if (activePointers.size >= 2) {
    startPinch();
  } else if (activePointers.size === 1) {
    const [pointerId, remaining] = activePointers.entries().next().value;
    startPan(pointerId, remaining);
  } else {
    if (!cancelled && !gestureWasPinch && wasPan && !gestureNeedsRender) selectAt(point.x, point.y);
    else if (gestureNeedsRender) renderRequest();
    pointerStart = undefined;
    dragDistance = 0;
    gestureWasPinch = false;
    gestureNeedsRender = false;
  }
}
canvas.addEventListener("pointerdown", event => {
  if (event.pointerType === "mouse" && event.button !== 0) return;
  if (event.pointerType === "touch") event.preventDefault();
  canvas.setPointerCapture(event.pointerId);
  const point = canvasPoint(event);
  activePointers.set(event.pointerId, point);
  if (activePointers.size === 1) {
    gestureWasPinch = false;
    gestureNeedsRender = false;
    if (state.mode === "translate") {
      const r = plotRect();
      pointerStart = undefined;
      if (!currentPattern() || point.x < r.left || point.x > r.left + r.width || point.y < r.top || point.y > r.top + r.height) return;
      translationPointer = {pointerId:event.pointerId, start:point, beforeCorners:clone(state.translationCorners),
        anchor:state.translationCorners[0] || translationModelPoint(point), dragged:false};
      return;
    }
    startPan(event.pointerId, point);
  } else {
    startPinch();
  }
});
function translationModelPoint(point) {
  const r = plotRect();
  return modelFromScreen(Math.max(r.left, Math.min(r.left + r.width, point.x)),
    Math.max(r.top, Math.min(r.top + r.height, point.y)));
}
canvas.addEventListener("pointermove", event => {
  const point = canvasPoint(event);
  if (!activePointers.has(event.pointerId)) {
    if (!activePointers.size && state.mode === "translate" && state.translationCorners.length === 1) {
      translationPreview = translationModelPoint(point); scheduleDraw();
    }
    return;
  }
  activePointers.set(event.pointerId, point);
  if (translationPointer?.pointerId === event.pointerId) {
    if (Math.hypot(point.x - translationPointer.start.x, point.y - translationPointer.start.y) > 3)
      translationPointer.dragged = true;
    if (translationPointer.dragged) {
      state.translationCorners = [translationPointer.anchor];
      translationPreview = translationModelPoint(point); scheduleDraw();
    }
    return;
  }
  if (pinchStart && activePointers.size >= 2) {
    updatePinch();
  } else if (pointerStart?.pointerId === event.pointerId) {
    const dx = point.x - pointerStart.x, dy = point.y - pointerStart.y;
    dragDistance = Math.max(dragDistance, Math.hypot(dx, dy));
    if (dragDistance > 3) {
      gestureNeedsRender = true;
      const r = plotRect();
      state.center = [pointerStart.center[0] - dx * state.width / r.width,
                      pointerStart.center[1] + dy * state.height / r.height];
      scheduleDraw();
    }
  }
});
canvas.addEventListener("pointerup", event => finishPointer(event));
canvas.addEventListener("pointercancel", event => finishPointer(event, true));
canvas.addEventListener("lostpointercapture", event => finishPointer(event, true));
canvas.addEventListener("wheel", event => {
  if (!Number.isFinite(event.deltaY) || event.deltaY === 0) return;
  event.preventDefault();
  if (translationPointer) return;
  const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? plotRect().height : 1;
  const factor = Math.exp(event.deltaY * unit * .002);
  state.scale = Math.max(.1, Math.min(5, state.scale * factor));
  $("field-slider").value = state.scale;
  viewSize(); updateSummary(); scheduleDraw(); renderRequest();
}, {passive:false});
document.addEventListener("keydown", event => {
  if (event.ctrlKey || event.metaKey || event.altKey || event.isComposing || event.keyCode === 229 ||
      event.defaultPrevented || event.target?.isContentEditable || document.activeElement?.isContentEditable ||
      ["INPUT","SELECT","TEXTAREA"].includes(document.activeElement?.tagName) || $("completion-dialog").open) return;
  const key = event.key.toLowerCase();
  if (key === "r") setMode("boundary");
  else if (key === "v") setMode("vector");
  else if (key === "m") setMode("cell");
  else if (key === "c") centerView();
  else if (key === "f") regionPreset([true,true,true,true]);
  else if (key === "1") regionPreset([true,false,false,true]);
  else if (key === "2") regionPreset([false,true,true,false]);
  else if (key === "escape") { clearTranslationSelection(); state.mode = "idle"; updateSummary(); }
});
window.addEventListener("resize", () => {
  if (metadata) renderRequest();
  drawPeriodPlot();
  for (const panel of experiments) panel.plot?.();
});

loadMetadata().catch(fail);
