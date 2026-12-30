"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");
const {harness, fixture} = require("./state_consistency.test.js");

function setup() {
  const h = harness();
  h.app.setPattern(fixture());
  h.app.state.boundary = [[0,0],[1,0]];
  for (const [id,value,min,max] of [["start","0",-10000,10000],["length","30",.01,1000],
    ["width","1",.001,20],["cutoff",".5",.001,5]])
    Object.assign(h.node("registry-"+id),{value,min:String(min),max:String(max)});
  h.node("registry-layer").value = "";
  h.node("registry-mode").value = "mutual";
  for (const id of ["overlay","show-t","show-n","show-z","show-r"]) h.node("registry-"+id).checked = true;
  vm.runInContext(fs.readFileSync(path.join(__dirname,"experimental.js"),"utf8"),h.sandbox);
  h.app.updateSummary();
  return h;
}
const plain = value => JSON.parse(JSON.stringify(value));
const result = {summary:"1 pair", pairs:[{id1:"G1[0,0,0]",id2:"G2[0,0,0]",branch:[0,0],
  layer:0, layer2:0, competing:[], dt:.1,dn:0,dz:0,ut:.1,un:0,s:.05,distance:.1,p1:[.1,0],p2:[0,0]}],
  unmatched:[{grain:0,point:[1,0]}], band:[[0,-1],[30,-1],[30,1],[0,1]]};
const match = {label:"1 ∶ 1 · L 1 · E 0",summary:"1 p₁ / (1 p₂) = 1",length:1,error:0,k1:[1,0],k2:[1,0],d1:0,d2:0,s1:1,s2:1,q1:0,q2:0,parallel:0,normal:0,
  misfit:0,v1:[1,0],v2:[1,0],step1:"one",step2:"one"};
async function periodicity(h) {
  const pending = h.node("gb-analyze").handlers.click();
  h.reply(h.last("recurrence"), {lengths:[0,.5,1,2],d1:[0,.5,0,0],d2:[0,.5,0,0],error:[0,.5,0,0],
    matches:[match,{...match,length:2,label:"2 ∶ 2 · L 2 · E 0"}],tangent:[1,0],normal:[0,1]});
  await pending;
}

test("all reference hints follow the selected G1 and G2 row step counts", async () => {
  const h = setup();
  await periodicity(h);
  for (const index of [0,1]) {
    h.node("gb-match").value = String(index);
    h.node("gb-match").handlers.change();
    const row = vm.runInContext("currentPeriodMatch()", h.sandbox);
    for (const panel of ["registry","primary","secondary"])
      assert(h.node(panel+"-ref-info").textContent.includes(row.label));
  }
});

test("local registry uses physical inputs and stays independent of view and display filtering",async () => {
  const h = setup(), a = h.app;
  a.state.grainDisplacements[0].push({bounds:[-1,1,-1,1],delta:[.1,0]});
  const original = plain(a.sessionState());
  const pending = h.node("registry-run").handlers.click();
  const job = h.last("registry");
  assert.equal(job.request.layer,null);
  assert.equal(job.request.mode,"mutual");
  assert.equal(job.request.reference,null);
  assert.deepEqual(plain(job.request.grain_displacements),original.grain_displacements);
  h.reply(job,result); await pending;
  assert.match(h.node("registry-detail").textContent,/G1\[0,0,0\]/);
  h.node("registry-fit").handlers.click(); a.draw();
  assert.deepEqual(plain(a.sessionState()),original);
  a.state.displayRotation = 65;
  a.state.regions = [false,true,false,true]; a.state.visibleLayers[0].clear();
  a.updateSummary(); a.draw();
  assert(!h.node("registry-csv").disabled);
  a.state.translations[0][0] = .1;
  a.updateSummary();
  assert(h.node("registry-csv").disabled);
});

test("reject stale registry jobs and invalidate only a used GB reference", async () => {
  const h = setup();
  const pending = h.node("registry-run").handlers.click(), old = h.last("registry");
  h.node("registry-length").value = ""; h.node("registry-length").handlers.input();
  assert(h.node("registry-run").disabled);
  h.reply(old,result); await pending;
  assert(h.node("registry-csv").disabled);
  h.node("registry-length").value = "4.5"; h.node("registry-length").handlers.input();
  await periodicity(h);
  for (const checked of [false,true]) {
    h.node("registry-reference").checked = checked;
    h.node("registry-reference").handlers.change();
    h.node("registry-mode").value = "ordered";
    const request = h.node("registry-run").handlers.click();
    const job = h.last("registry");
    assert.equal(!!job.request.reference,checked);
    h.reply(job,result); await request;
    assert(!h.node("registry-csv").disabled);
    h.node("gb-match").value = checked ? "0" : "1";
    h.node("gb-match").handlers.change();
    assert.equal(h.node("registry-csv").disabled,checked);
  }
});

const plane = {label:"(0 1 0)", hkl:[0,1,0], intersections:[1,0], segments:[
  {grain:0,index:2,ends:[[.5,-1],[.5,1]],extra:true,hit:[.5,0]},
]};
const primary = {summary:"crossings",length:1,planes:[plane],
  solutions:[{label:"first",detail:"first sum"},{label:"second",detail:"second sum"}]};

test("primary plane and vector selections keep the same GB and crystallographic model",async () => {
  const h = setup(), a = h.app;
  assert(h.node("primary-run").disabled);
  h.node("primary-family").value = "1 1 3";
  h.node("primary-anchor").value = "0";
  await periodicity(h);
  const before = plain(a.sessionState());
  const pending = h.node("primary-run").handlers.click(), job = h.last("primary");
  assert.equal(job.request.family,"1 1 3");
  assert.equal(job.request.anchor,0);
  assert.equal(job.request.reference.length,1);
  h.reply(job,primary); await pending;
  h.node("primary-numbers").checked = true;
  h.node("primary-fit").handlers.click(); a.draw();
  assert.match(h.node("primary-hits").textContent,/1 \/ 0/);
  h.node("primary-solution").value = "1"; h.node("primary-solution").handlers.change();
  assert.equal(h.node("primary-detail").textContent,"second sum");
  assert.deepEqual(plain(a.sessionState()), before);
  h.node("gb-match").value = "1"; h.node("gb-match").handlers.change();
  assert(h.node("primary-csv").disabled);
});

test("pending primary results cannot replace a new plane family or a lost GB reference",async () => {
  const h = setup();
  await periodicity(h);
  const pending = h.node("primary-run").handlers.click(), job = h.last("primary");
  h.node("primary-family").value = "110"; h.node("primary-family").handlers.input();
  h.reply(job,primary); await pending;
  assert(h.node("primary-csv").disabled);
  h.node("gb-tolerance").value = "0"; h.node("gb-tolerance").handlers.input();
  assert(h.node("primary-run").disabled);
});

const secondary = {summary:"drift",spacing:20,markers:[{length:1,label:"λ"}],phase:[
  {s:0,cycles:.4,drift:.4,wrapped:.4},
  {s:1,cycles:.5,drift:.5,wrapped:-.5},
  {s:2,cycles:.6,drift:.6,wrapped:-.4},
]};

test("secondary predictions follow the chosen repeat and scan limit, not display geometry", async () => {
  const h = setup(), a = h.app;
  h.node("secondary-markers").checked = true;
  h.node("secondary-mode").value = "relative";
  h.node("secondary-phase0").value = ".4";
  assert(h.node("secondary-run").disabled);
  await periodicity(h);
  const original = plain(a.sessionState());
  const pending = h.node("secondary-run").handlers.click(), job = h.last("secondary");
  assert.equal(job.request.max_length,2);
  assert.equal(job.request.phase0,.4);
  assert.equal(job.request.reference.length,1);
  h.reply(job,secondary); await pending;
  assert(h.textDraws.includes("λ"));
  assert.match(h.node("secondary-spacing").textContent,/7\.04000 nm/);
  h.node("secondary-sample").value = "1"; h.node("secondary-sample").handlers.input();
  assert.match(h.node("secondary-detail").textContent,/wrapped -0\.500000/);
  assert.deepEqual(plain(a.sessionState()),original);
  a.state.displayRotation = 37; a.updateSummary();
  assert(!h.node("secondary-csv").disabled);
  h.node("gb-match").value = "1"; h.node("gb-match").handlers.change();
  assert(h.node("secondary-csv").disabled);
  assert.equal(vm.runInContext("secondaryPanel.returnMarkers().length", h.sandbox),0);
  h.node("secondary-phase0").value = "11"; h.node("secondary-phase0").handlers.input();
  assert(h.node("secondary-run").disabled);
});

test("wrapped phase curves break at positive and negative half-integer changes", () => {
  const h = setup(), axes = {c:h.node("secondary-plot").getContext("2d"),x:x=>x,y:y=>y};
  const phaseCurve = vm.runInContext("phaseCurve",h.sandbox);
  for (const samples of [secondary.phase, secondary.phase.map(p => ({...p, cycles:-p.cycles}))]) {
    for (const [field,expected] of [["wrapped",2],["drift",1]]) {
      let moves = 0; axes.c.moveTo = () => { moves++; };
      phaseCurve(axes,samples,field,samples[0]);
      assert.equal(moves,expected);
    }
  }
});

const candidate = {
  label:"First", summary:"G1/G2 layer cells: 2 / 2", atoms:[2,2], eligible:true,
  vertices:[[[0,0],[1,0],[1,2],[0,2]],[[0,0],[1,.01],[1.01,2.01],[.01,2]]],
  sources:["CSL","symmetry","symmetry","symmetry"],
};
const other = {...candidate,label:"Second",summary:"Alternate edge",
  vertices:candidate.vertices.map(poly => poly.map(([x,y])=>[x+y,y]))};

async function symmetrySetup() {
  const h = setup();
  h.node("local-distance").value = ".1";
  h.node("symmetry-show").checked = true;
  h.node("manual-info").scrollIntoView = () => {};
  await periodicity(h);
  return h;
}
async function replyCells(h,candidates,job=h.last("symmetry_cells")) {
  h.reply(job,{message:candidates.length ? "Completed." : "No shared symmetry.",candidates});
  await Promise.resolve();
}

test("the overlay switch also masks late results, redraws and translation previews", async () => {
  const h = await symmetrySetup(), a = h.app;
  const master = h.node("experimental-overlays");
  const c = h.node("map").getContext("2d");
  const strokes = [];
  c.stroke = () => strokes.push([c.strokeStyle, c.lineWidth]);
  function mapStrokes() {
    strokes.length = h.textDraws.length = 0;
    a.draw();
    assert(h.textDraws.includes("B1") && h.textDraws.includes("B2"));
    return strokes.slice();
  }
  h.node("gb-vectors").checked = false;
  const base = mapStrokes();
  h.node("gb-vectors").checked = true;
  assert.notDeepEqual(mapStrokes(), base);
  const pending = h.node("registry-run").handlers.click();
  const count = h.messages.length;
  master.checked = false;
  master.handlers.change();
  await replyCells(h,[candidate]);
  h.reply(h.last("registry"),result);
  await pending;
  assert.deepEqual(mapStrokes(), base);
  a.state.translationCorners = [[0,0]];
  assert.deepEqual(mapStrokes(), base);
  vm.runInContext("translationPreview = [1,1]",h.sandbox);
  assert.deepEqual(mapStrokes(), base);
  vm.runInContext("translationPreview = null",h.sandbox);
  a.state.translationCorners.push([1,1]);
  assert.deepEqual(mapStrokes(), base);
  assert(!h.node("registry-csv").disabled);
  assert.equal(h.node("symmetry-detail").textContent,candidate.summary);
  master.checked = true;
  master.handlers.change();
  const restored = mapStrokes();
  a.state.translationCorners = [];
  assert.notDeepEqual(mapStrokes(), restored);
  for (const id of ["registry-overlay","symmetry-show","gb-vectors"]) {
    const previous = mapStrokes();
    assert(h.node(id).checked);
    h.node(id).checked = false;
    assert.notDeepEqual(mapStrokes(), previous);
  }
  assert.deepEqual(mapStrokes(), base);
  assert.equal(h.messages.length, count);
});

test("a GB return previews both lattice polygons without changing the model", async () => {
  const h = await symmetrySetup(), a = h.app;
  const before = plain(a.sessionState());
  const job = h.last("symmetry_cells");
  assert.deepEqual(plain(job.request.reference),match);
  assert.equal(job.request.cutoff,.1);
  await replyCells(h,[candidate,other]);
  assert.equal(h.node("symmetry-detail").textContent,candidate.summary);
  assert.equal(h.node("symmetry-choice").value,"0");
  const strokes = [];
  const c = h.node("map").getContext("2d");
  c.stroke = () => strokes.push(c.strokeStyle);
  const panel = vm.runInContext("symmetryPreview",h.sandbox);
  panel.underlay(c);
  assert.deepEqual(strokes,plain(a.state.colors));
  h.node("symmetry-choice").value = "1"; h.node("symmetry-choice").handlers.change();
  assert.equal(h.node("symmetry-detail").textContent,other.summary);
  h.node("symmetry-fit").handlers.click();
  assert(Math.abs(a.state.center[0]-1.51)<1e-12 && Math.abs(a.state.center[1]-1.005)<1e-12);
  assert.deepEqual(plain(a.sessionState()),before);
  a.state.displayRotation = 90; a.updateSummary();
  assert.equal(h.last("symmetry_cells"),job);
  h.node("symmetry-show").checked = false; panel.underlay(c);
  assert.equal(strokes.length,2);
});

test("symmetry preview rejects stale matches and refreshes eligibility on a cutoff change",async () => {
  const h = await symmetrySetup();
  const old = h.last("symmetry_cells");
  h.node("gb-match").value = "1"; h.node("gb-match").handlers.change();
  assert.equal(h.last("symmetry_cells").request.reference.length,2);
  await replyCells(h,[candidate,other]);
  await replyCells(h,[],old);
  assert.equal(h.node("symmetry-message").textContent,"Completed.");
  h.node("symmetry-choice").value = "1"; h.node("symmetry-choice").handlers.change();
  h.node("local-distance").value = ".005"; h.node("local-distance").handlers.input();
  assert(h.node("symmetry-use").disabled);
  assert.equal(h.last("symmetry_cells").request.cutoff,.005);
  await replyCells(h,[{...other,eligible:false},candidate]);
  assert.equal(h.node("symmetry-choice").value,"0","same polygon after ranking changes");
  assert.equal(h.node("symmetry-detail").textContent,other.summary);
  assert(h.node("symmetry-use").disabled);
  h.node("gb-match").value = "0"; h.node("gb-match").handlers.change();
  await replyCells(h,[]);
  assert.equal(h.node("symmetry-message").textContent,"No shared symmetry.");
  assert(h.node("symmetry-use").disabled);
  h.node("gb-match").value = "1"; h.node("gb-match").handlers.change();
  h.app.state.boundary = []; h.app.updateSummary();
  await replyCells(h,[candidate]);
  assert(!vm.runInContext("symmetryPreview.selected()",h.sandbox));
});

test("Use cell transfers the selected actual vertices and counts them without applying strain",async () => {
  const h = await symmetrySetup(), a = h.app;
  const before = plain(a.sessionState());
  await replyCells(h,[candidate,other]);
  h.node("symmetry-choice").value = "1"; h.node("symmetry-choice").handlers.change();
  const pending = h.node("symmetry-use").handlers.click();
  const count = h.last("count");
  assert.deepEqual(plain(count.request.polygons),other.vertices);
  assert.equal(count.request.layer,0);
  assert.equal(h.node("symmetry-show").checked,false);
  assert(h.node("manual-panel").open);
  h.reply(count,{interior:[[0],[0]],boundary:[[6],[6]],areas:[2,2]}); await pending;
  assert.match(h.node("manual-info").textContent,/G1: 6 atoms/);
  assert.deepEqual(plain(a.state.manual.map(v=>v.source)),other.sources);
  assert(a.state.manual.every(v=>v.layer === 0));
  assert.deepEqual(plain(a.state.manual[1].position),[1.005,.005]);
  assert.deepEqual({...plain(a.sessionState()),manual:[]},before);
  assert(!h.node("manual-near-hint").hidden);
  assert(h.node("symmetry-use").disabled);
  assert.match(h.node("symmetry-hint").textContent,/Clear/);
  await h.node("symmetry-use").handlers.click();
  assert.equal(h.last("count"),count, "transfer cannot overwrite an existing manual selection");
  h.node("clear-cell").handlers.click();
  assert(!h.node("symmetry-use").disabled);
  h.node("gb-match").value = "1"; h.node("gb-match").handlers.change();
  assert(h.node("symmetry-show").checked);
});

test("translated or strained geometry cannot transfer a preview, even if a job replies as eligible",async () => {
  for (const move of [false,true]) {
    const h = await symmetrySetup(), a = h.app;
    if (move) a.state.grainDisplacements[0].push({bounds:null,delta:[.2,0]});
    else a.state.deformations[0][0][0] = 1.01;
    a.updateSummary(); await periodicity(h); await replyCells(h,[candidate]);
    assert(h.node("symmetry-use").disabled);
    await h.node("symmetry-use").handlers.click();
    assert.equal(a.state.manual.length,0);
  }
});

test("an unavailable count preserves the four transferred vertices and both layer indices",async () => {
  const h = await symmetrySetup(), a = h.app;
  vm.runInContext("metadata.homophase = false; metadata.grains = [metadata, metadata]; metadata.scale = 1", h.sandbox);
  await replyCells(h,[candidate]);
  const pending = h.node("symmetry-use").handlers.click(), count = h.last("count");
  assert.deepEqual(plain(count.request.layer),[0,0]);
  h.reject(count); await pending;
  assert.equal(a.state.manual.length,4);
  assert(a.state.manual.every(v=>v.layer === 0 && v.layer2 === 0));
  assert.match(h.node("manual-info").textContent,/Count unavailable/);
});
