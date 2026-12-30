"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const {harness, fixture} = require("./state_consistency.test.js");

function setup() {
  const h = harness();
  h.app.state.angle = 22;
  h.app.setPattern(fixture(22));
  h.node("gb-mode").value = "families";
  h.node("gb-first").value = "111";
  h.node("gb-second").value = "331";
  h.node("gb-follow").value = "middle";
  h.node("gb-mode").handlers.change();
  return h;
}
const options = [
  {label:"first", planes:["(1 −1 1)", "(3 −3 1)"], middle:[.4,.92], vectors:[[.41,.90],[.41,.91]]},
  {label:"second", planes:["(1 −1 1)", "(3 −3 −1)"], middle:[.2,.98], vectors:[[.41,.90],[.7,.71]]},
];
const plain = value => JSON.parse(JSON.stringify(value));

async function previewPairs(h, choices) {
  const preview = h.node("gb-preview").handlers.click();
  h.reply(h.last("boundary_options"), choices);
  await preview;
}

test("GB definition previews all options and applies only the chosen trace through B1", async () => {
  const h = setup(), a = h.app;
  a.state.boundary = [[2, 1], [2, 4]];
  a.state.atoms = [{position:[2, 1], grain:0}];
  const original = plain(a.sessionState());
  const request = h.node("gb-preview").handlers.click();
  const job = h.last("boundary_options");
  assert.equal(job.request.family2,"331");
  h.reply(job, options); await request;
  h.node("gb-solution").value = "1";
  h.node("gb-follow").value = "1";
  h.node("gb-follow").handlers.change();
  assert.deepEqual(plain(a.sessionState()), original, "preview must not apply");
  h.node("gb-apply").handlers.click();
  assert.deepEqual(plain(a.state.boundary), [[2,1], [2.7,1.71]]);
  assert.deepEqual({...plain(a.sessionState()), boundary:original.boundary},original);
  assert.equal(h.last("index_boundary").request.max_index, 12);
  assert(a.currentPattern());
});

test("pair alignment uses the common trace and exact θ even in the manual preset snap range", async () => {
  const h = setup(), a = h.app;
  const angle = 20.04470934769067, preset = 20.049975724151484;
  a.setMetadata({layers:1,max_angle:90,reference_labels:[],layer_spacing:1,axial_period:1,
    presets:[{angle:preset,name:"Σ33a",label:"Σ33a"}]});
  a.state.angle = 20;
  a.setPattern(fixture(20));
  a.state.boundary = [[2,1],[3,1]];
  a.state.displayRotation = 23;
  a.state.atoms = [{position:[2,1],grain:0}];
  h.node("gb-first").value = "9 9 17";
  h.node("gb-second").value = "13 13 12";
  h.node("gb-follow").value = "1";
  const selected = {...options[0], planes:["(9 −9 17)","(13 −13 12)"], alignment:{angle,vector:[0,1]}};
  const other = {...options[1], alignment:{angle:null,vector:null,reason:"Outside the allowed range."}};
  await previewPairs(h,[other,selected]);
  assert(h.node("gb-align").disabled);
  assert.match(h.node("gb-align-info").textContent,/Outside/);
  h.node("gb-solution").value = "1";
  h.node("gb-solution").handlers.change();
  assert(!h.node("gb-align").disabled);
  assert.match(h.node("gb-align-info").textContent,/20\.04470935°/);
  assert.match(h.node("gb-align-info").textContent,/Clears measurements/);
  h.node("gb-apply").handlers.click();
  assert.equal(a.state.angle,20);
  assert.deepEqual(plain(a.state.boundary),[[2,1],[2+.41,1+.91]]);
  const refresh = h.node("gb-align").handlers.click();
  assert.equal(a.state.angle,angle);
  assert.equal(h.last("index_boundary").request.angle,angle);
  assert.equal(h.last("boundary_options").request.angle,angle);
  assert.deepEqual(plain(a.state.boundary),[[2,1],[2,2]]);
  assert.equal(a.state.displayRotation,23);
  assert.equal(a.state.atoms.length,0);
  assert.equal(h.node("preset").value,"");
  assert.match(h.node("plot-title").textContent,/20\.04470935°/);
  assert(h.node("gb-align").disabled);
  h.reply(h.last("boundary_options"), [selected,other]); await refresh;
  assert.equal(h.node("gb-solution").value,"0", "restore by signed planes after sorting");
  assert.match(h.node("gb-message").textContent,/aligned/);
  assert.match(h.node("gb-align-info").textContent,/already coincide/);
  h.flush(45);
  assert.equal(h.last("render").request.angle,angle);
  a.changeAngle(angle);
  assert.equal(a.state.angle,preset, "manual entry still snaps to Σ33a");
  assert.equal(h.node("preset").value,String(preset));
  assert.match(h.node("plot-title").textContent,/20\.05°/);
});

test("alignment cannot discard translations, manual moves or an active fit", async () => {
  const h = setup(), a = h.app;
  const target = {...options[0], alignment:{angle:22.00171367,vector:[0,1]}};
  await previewPairs(h,[target]);
  for (const change of [
    {translations:[[0,0],[.1,0]]},
    {grainDisplacements:[[{bounds:[0,1,0,1],delta:[0,.2]}],[]]},
    {manualFit:{},nearCell:{}},
  ]) {
    Object.assign(a.state,change);
    a.updateSummary();
    assert(h.node("gb-align").disabled);
    assert.match(h.node("gb-align-info").textContent,/Restore/);
    h.node("gb-align").handlers.click();
    assert.equal(a.state.angle,22);
    assert.equal(a.state.boundary.length,0);
    for (const [key,value] of Object.entries(change)) assert.equal(a.state[key],value);
    a.resetSelections();
  }
  a.state.translations = [[0,0],[.1,0]];
  await previewPairs(h,[{...target,alignment:{angle:22,vector:[1,0]}}]);
  h.node("gb-align").handlers.click();
  assert.deepEqual(plain(a.state.boundary),[[0,0],[1,0]]);
  assert.deepEqual(plain(a.state.translations),[[0,0],[.1,0]]);
});

test("stale pair previews and reranking responses cannot change the new geometry", async () => {
  const h = setup(), a = h.app;
  const target = {...options[0],alignment:{angle:22.00171367,vector:[0,1]}};
  await previewPairs(h,[target]);
  h.node("gb-first").value = "110";
  h.node("gb-align").handlers.click();
  assert.equal(a.state.angle,22);
  h.node("gb-first").value = "111";
  const refresh = h.node("gb-align").handlers.click();
  assert.deepEqual(plain(a.state.boundary),[[0,0],[0,1]]);
  const old = h.last("boundary_options");
  a.changeAngle(30);
  h.reply(old,[target]); await refresh;
  assert.equal(a.state.angle,30);
  assert.equal(a.state.boundary.length,0);
  assert(h.node("gb-align").disabled);
});

test("a stale GB calculation cannot replace a later definition or a different Miller bound", async () => {
  const h = setup(), a = h.app;
  const preview = h.node("gb-preview").handlers.click();
  h.node("gb-first").handlers.input();
  h.reply(h.last("boundary_options"), options); await preview;
  assert(h.node("gb-apply").disabled);
  a.state.boundary = [[0,0],[1,0]]; a.updateSummary();
  const obsolete = h.last("index_boundary");
  a.state.center = [2,.1]; a.state.displayRotation = 74; a.updateSummary();
  assert.equal(h.last("index_boundary"), obsolete, "view changes preserve model indexing");
  h.node("gb-max-index").value = "6";
  h.node("gb-max-index").handlers.change();
  const current = h.last("index_boundary");
  assert.equal(a.sessionState().gb_max_index, 6);
  assert.equal(current.request.max_index, 6);
  const grains = [{candidates:[]}, {candidates:[]}];
  h.reply(current,{summary:"new",grains}); await Promise.resolve();
  h.reply(obsolete,{summary:"old",grains}); await Promise.resolve();
  assert.equal(h.node("gb-index").textContent, "new");
});

test("picking one atom twice cannot define a boundary or request indices", async () => {
  const h = setup(), a = h.app;
  a.setMode("boundary");
  const xy = a.screen([0,0]);
  await a.selectAt(...xy);
  await a.selectAt(...xy);
  assert.equal(a.state.boundary.length, 1);
  assert.equal(a.state.mode,"boundary");
  assert.equal(h.last("index_boundary"),undefined);
});

function periodicityFixture() {
  const h = setup();
  h.app.state.boundary = [[2,1], [3,1]];
  h.app.updateSummary();
  return h;
}
const match = {
  label:"5 ∶ 5 · L 5 · E 0", summary:"5 p₁ / (5 p₂) = 1\nG1   5 × a₁ [1 0 0]\nG2   5 × a₂ [1 0 0]",
  length:5, error:0, d1:0, d2:0, k1:[5,0], k2:[5,0],
  s1:5, s2:5, q1:0, q2:0, v1:[5,0], v2:[5,0],
  step1:"5 × a₁ [1 0 0]", step2:"5 × a₂ [1 0 0]", parallel:0, normal:0, misfit:0,
};
const period = {matches:[match], tangent:[1,0], normal:[0,1], lengths:[0,2.5,5,10],
  d1:[0,.2,0,.3], d2:[0,.3,0,.2], error:[0,.3,0,.3]};

test("GB periodicity overlays and Fit preserve both lattices, GB and selection", async () => {
  const h = periodicityFixture(), a = h.app;
  a.state.atoms = [{position:[2, 1], grain:0}];
  a.state.grainDisplacements = [[{bounds:null, delta:[.2,0]}],[]]; a.updateSummary();
  const original = plain(a.sessionState());
  const analysis = h.node("gb-analyze").handlers.click();
  const job = h.last("recurrence");
  assert.equal(job.request.max_length,150);
  assert.equal(job.request.tolerance,.1);
  h.reply(job,period); await analysis;
  assert.equal(h.node("gb-period-detail").textContent,match.summary);
  h.node("gb-fit").handlers.click();
  assert.deepEqual(plain(a.state.center), [4.5,1], "fit uses B1 and translated endpoints");
  assert.deepEqual(plain(a.sessionState()), original);
  assert(h.node("gb-vectors").checked);
  a.state.displayRotation = 30; a.updateSummary(); a.draw();
  assert(!h.node("gb-csv").disabled, "view rotation keeps matches");
  a.state.grainDisplacements[0].push({bounds:[0,1,0,1],delta:[.2,0]});
  a.updateSummary();
  assert(h.node("gb-analyze").disabled && h.node("gb-csv").disabled);
  assert.match(h.node("gb-period-status").textContent,/regional/);
});

test("GB periodicity rejects obsolete replies and clears results after inputs change", async () => {
  const h = periodicityFixture(), a = h.app;
  const first = h.node("gb-analyze").handlers.click(), obsolete = h.last("recurrence");
  a.state.boundary[1][1] = .5; a.updateSummary();
  const second = h.node("gb-analyze").handlers.click();
  h.reply(h.last("recurrence"),{...period,matches:[]}); await second;
  h.reply(obsolete,period); await first;
  assert.match(h.node("gb-period-status").textContent,/No minima/);
  assert(h.node("gb-csv").disabled);
  h.node("gb-max-length").value = "120.1";
  h.node("gb-max-length").handlers.input();
  h.node("gb-tolerance").value = "0";
  h.node("gb-tolerance").handlers.input();
  assert.equal(a.sessionState().gb_max_length,120.1);
  assert.equal(a.sessionState().gb_tolerance,0);
  const third = h.node("gb-analyze").handlers.click();
  h.reply(h.last("recurrence"),period); await third;
  assert(!h.node("gb-csv").disabled);
  a.state.deformations[0][0][0] = 1.01; a.updateSummary();
  assert(h.node("gb-csv").disabled);
});

test("E(L) focus follows the selection without changing model data or resampling", async () => {
  const h = periodicityFixture(), a = h.app;
  const original = plain(a.sessionState());
  const pending = h.node("gb-analyze").handlers.click();
  h.reply(h.last("recurrence"), period); await pending;
  h.node("gb-focus").handlers.click();
  assert.equal(+h.node("gb-pan").value, 3);
  assert(!h.node("gb-reset").disabled);
  h.node("gb-pan").value = "0"; h.node("gb-pan").handlers.input();
  h.node("gb-match").handlers.change();
  assert.equal(+h.node("gb-pan").value, 3, "dropdown brings selection back into view");
  h.node("gb-reset").handlers.click();
  assert(h.node("gb-reset").disabled);
  assert.deepEqual(plain(a.sessionState()), original);
});

test("the GB curve uses 2D hit testing and exports full samples even without matches", () => {
  const PeriodPlot = require("./period_plot.js");
  const plot = new PeriodPlot({...period,matches:[match,{length:5.001,error:.25}]},.1);
  const h = harness();
  plot.draw(h.node("gb-curve"),["#0077ff","#ffaa00"],0,2,{d1:true,d2:true,error:true});
  const [[x, y], [, y2]] = plot.points;
  assert.equal(plot.nearest(x, y),0);
  assert.equal(plot.nearest(x, y2),1);
  plot.focusMatch(1);
  assert(plot.span < .1 && plot.inRange(5.001), "focus resolves adjacent returns");
  const samples = new PeriodPlot({...period,matches:[]},0);
  assert.equal(plot.csv(),samples.csv());
  assert.equal(samples.csv(),"length,d1,d2,error\r\n0,0,0,0\r\n2.5,0.2,0.3,0.3\r\n5,0,0,0\r\n10,0.3,0.2,0.3\r\n");
});
