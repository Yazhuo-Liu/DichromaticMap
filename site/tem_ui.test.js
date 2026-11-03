"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const {harness, fixture} = require("./state_consistency.test.js");

function setup() {
  const h = harness(), workers = [], downloads = [], paints = [];
  h.app.setPattern(fixture());
  const defaults = {"tem-source":"grain1", "tem-element-1":"Ni", "tem-element-2":"Fe",
    "tem-thickness":"50", "tem-energy":"200", "tem-defocus":"-100", "tem-cs":"0",
    "tem-aperture":"20", "tem-pixels":"256"};
  for (const [id, value] of Object.entries(defaults)) h.node(id).value = value;
  h.node("tem-form").reportValidity = () => true;
  const dialog = h.node("tem-dialog");
  dialog.show = () => { dialog.open = true; };
  dialog.close = () => { dialog.open = false; dialog.handlers.close(); };
  for (const id of ["tem-source", "tem-open"]) h.node(id).focus = () => {};
  h.node("tem-image").hidden = true;
  h.node("tem-image").getContext = () => ({
    createImageData:(width, height) => ({data:new Uint8ClampedArray(width * height * 4)}),
    putImageData:value => paints.push(Array.from(value.data)),
  });
  h.sandbox.Worker = class {
    constructor(url, options) { this.url = url; this.options = options; this.messages = []; workers.push(this); }
    postMessage(value) { if (this.postFailure) throw new Error("Post failed"); this.messages.push(value); }
    terminate() { this.terminated = true; }
  };
  h.sandbox.Blob = Blob;
  h.sandbox.recordDownload = (blob, name) => downloads.push({blob, name});
  vm.runInContext("downloadBlob = (blob, name) => recordDownload(blob, name);", h.sandbox);
  vm.runInContext(fs.readFileSync(path.join(__dirname, "tem.js"), "utf8"), h.sandbox);
  const run = () => h.node("tem-form").handlers.submit({preventDefault() {}});
  const reply = (worker = workers.at(-1), id = worker.messages.at(-1).id, extra = {}) => {
    worker.onmessage({data:{id, type:"result", result:{width:2, height:2,
      intensity:new Float32Array([0, 1, 2, 3]).buffer,
      metadata:{display_range:[0, 3], warnings:["Approximate phase contrast."]},
      png:new Uint8Array([137, 80, 78, 71]).buffer, npz:new Uint8Array([80, 75]).buffer, ...extra}}});
  };
  return {...h, workers, downloads, paints, run, reply};
}

test("TEM stays opt-in and freezes physical inputs without cosmetic layer filtering", () => {
  const h = setup(), state = h.app.state;
  assert.equal(h.workers.length, 0);
  h.node("tem-open").handlers.click();
  assert.equal(h.workers.length, 0, "opening controls alone does not load another Python runtime");
  state.lattice2 = "BCC"; state.axis2 = "111"; state.ratio = .8;
  state.visibleLayers = [new Set(), new Set()]; state.displayRotation = 31;
  state.grainDisplacements = [[{bounds:null, delta:[.5, .25]}], []];
  const main = h.app.worker;
  h.run();
  const worker = h.workers[0], request = worker.messages[0];
  assert.equal(worker.url, "./tem_worker.js");
  assert.deepEqual(Array.from(request.structure.lattice), ["FCC", "BCC"]);
  assert.deepEqual(Array.from(request.structure.axis), ["110", "111"]);
  assert.equal(request.structure.scale, .8); assert.equal(request.structure.display_rotation_deg, 31);
  assert.equal("visible_layers" in request.structure, false);
  state.grainDisplacements[0][0].delta[0] = 99;
  assert.equal(request.structure.grain_displacements[0][0].delta[0], .5);
  assert.equal(h.app.worker, main); assert(!main.terminated);
});

test("boundary preview requires an explicit GB and malformed settings do not start a worker", () => {
  const h = setup();
  h.node("tem-source").value = "boundary1"; h.run();
  assert.equal(h.workers.length, 0); assert.match(h.node("tem-status").textContent, /Pick GB/);
  h.app.state.boundary = [[0, 0], [1, 0]];
  h.node("tem-thickness").value = ""; h.run();
  assert.equal(h.workers.length, 0); assert.match(h.node("tem-status").textContent, /finite/);
  h.node("tem-thickness").value = "50";
  h.node("tem-source").value = "boundary2"; h.run();
  const request = h.workers[0].messages[0];
  assert.equal(request.parameters.source, "boundary"); assert.equal(request.parameters.arrangement, 2);
});

test("a completed image uses transferred intensity and exports the same frozen PNG and raw data", () => {
  const h = setup(); h.run(); h.reply();
  assert.equal(h.node("tem-image").hidden, false);
  assert.deepEqual(h.paints[0], [0,0,0,255,85,85,85,255,170,170,170,255,255,255,255,255]);
  assert.match(h.node("tem-result-info").textContent, /200 keV/);
  assert.equal(h.node("tem-save-png").disabled, false);
  h.node("tem-save-png").handlers.click(); h.node("tem-save-data").handlers.click();
  assert.deepEqual(h.downloads.map(item => [item.name, item.blob.size]),
    [["dichromatic-hrtem-preview.png", 4], ["dichromatic-hrtem-preview.npz", 2]]);
  h.node("tem-energy").value = "300"; h.node("tem-form").handlers.input();
  assert.match(h.node("tem-status").textContent, /recorded parameters/);
  assert.match(h.node("tem-result-info").textContent, /200 keV/);
});

test("cancel and stale replies cannot affect the main worker or a replacement TEM preview", () => {
  const h = setup(), main = h.app.worker;
  h.run(); const first = h.workers[0], oldId = first.messages[0].id;
  h.node("tem-cancel").handlers.click();
  assert(first.terminated); assert(!main.terminated);
  assert.equal(h.node("tem-run").disabled, false);
  h.run(); const second = h.workers[1];
  h.reply(first, oldId); assert.equal(h.paints.length, 0);
  first.onerror({message:"Late obsolete error"});
  assert.equal(h.node("tem-run").disabled, true);
  h.reply(second); assert.equal(h.paints.length, 1);
});

test("worker failure, timeout and dialog closure stay recoverable", () => {
  const h = setup();
  h.run(); h.workers[0].onerror({message:"Runtime unavailable"});
  assert.match(h.node("tem-status").textContent, /Runtime unavailable/);
  h.run(); h.flush(120000);
  assert(h.workers[1].terminated); assert.match(h.node("tem-status").textContent, /timed out/);
  h.run(); h.node("tem-close").handlers.click();
  assert(h.workers[2].terminated); assert.equal(h.node("tem-run").disabled, false);
  h.run(); h.reply(); assert.equal(h.paints.length, 1);
});

test("parameter editing during a calculation keeps valid snapshot results with a clear stale-settings notice", () => {
  const h = setup(); h.run();
  h.node("tem-thickness").value = ""; h.reply();
  assert.equal(h.paints.length, 1); assert.match(h.node("tem-status").textContent, /Settings changed/);
  assert.equal(h.node("tem-save-data").disabled, false);
  assert.match(h.node("tem-result-info").textContent, /thickness 50 Å/);
});

test("malformed image results never replace a valid displayed preview", () => {
  const h = setup(); h.run(); h.reply();
  h.run(); h.reply(undefined, undefined, {intensity:new Float32Array([NaN,1,2,3]).buffer});
  assert.equal(h.paints.length, 1);
  assert.match(h.node("tem-status").textContent, /Invalid intensity/);
  assert.equal(h.node("tem-save-png").disabled, false, "the explicitly previous result remains exportable");
});

test("dialog keys do not trigger main-plot shortcuts and Escape closes only the preview", () => {
  const h = setup(); h.run();
  let stopped = 0;
  h.node("tem-dialog").handlers.keydown({key:"v", stopPropagation() { stopped++; }});
  h.node("tem-dialog").handlers.keydown({key:"Escape", stopPropagation() { stopped++; }, preventDefault() {}});
  assert.equal(stopped, 2); assert(h.workers[0].terminated); assert(!h.app.worker.terminated);
});
