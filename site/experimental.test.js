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
const match = {length:1,error:0,k1:[1,0],k2:[1,0],d1:0,d2:0,s1:1,s2:1,q1:0,q2:0,parallel:0,normal:0,
  misfit:0,v1:[1,0],v2:[1,0],step1:"one",step2:"one"};
async function periodicity(h) {
  const pending = h.node("gb-analyze").handlers.click();
  h.reply(h.last("recurrence"), {lengths:[0,.5,1,2],d1:[0,.5,0,0],d2:[0,.5,0,0],error:[0,.5,0,0],
    matches:[match,{...match,length:2}],tangent:[1,0],normal:[0,1]});
  await pending;
}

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
