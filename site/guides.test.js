"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const vm = require("node:vm");
const {harness, fixture} = require("./state_consistency.test.js");

function setup() {
  const h = harness();
  const app = h.app;
  app.state.angle = 0;
  // [110] zone, x = [-1 1 0], y = [0 0 1]. Same traces for both grains.
  const guides = [0, 1].flatMap(grain => [
    {grain, family:"100", plane:"(0 0 1)", direction:"[1 −1 0]", vector:[-1, 0]},
    {grain, family:"110", plane:"(1 −1 0)", direction:"[0 0 1]", vector:[0, 1]},
  ]);
  app.setPattern({...fixture(0), guides});
  app.updateSummary();
  const api = vm.runInContext("({guideLines, plotRect})", h.sandbox);
  const check = (id, checked) => {
    h.node(id).checked = checked;
    h.node(id).handlers.change();
  };
  return {h, app, api, check};
}

test("guides select families per grain, clip lines to the viewport, and switch index labels", () => {
  const {h, app, api, check} = setup();
  assert.equal(api.guideLines().length, 0);
  assert.equal(h.node("guide-0-111").disabled, true, "missing traces cannot be selected");
  check("show-guides", true);
  assert.equal(api.guideLines().length, 2);
  const [first, second] = api.guideLines();
  const r = api.plotRect();
  assert.equal(first.ends[0][0], r.left + r.width);
  assert.equal(second.ends[0][0], r.left, "coincident traces use opposite label ends");
  assert(h.textDraws.includes("(0 0 1)"));
  check("guide-0-110", true);
  check("guide-1-100", false);
  assert.deepEqual(Array.from(api.guideLines(), line => line.guide.grain), [0, 0]);
  h.node("guide-label").value = "direction";
  h.node("guide-label").handlers.change();
  assert(h.textDraws.includes("[1 −1 0]"));
  assert(h.textDraws.includes("[0 0 1]"));
  assert(app.currentPattern(), "guide choices do not invalidate numerical results");
});

test("guide anchors snap to atoms or retain free model positions across view rotation and pan", async () => {
  const {h, app, api} = setup();
  app.state.displayRotation = 27;
  app.state.center = [.2, -.1];
  app.state.boundary = [[0,0], [1,0]];
  h.node("pick-guide").handlers.click();
  assert.equal(h.node("show-guides").checked, true);
  assert.equal(app.sessionState().mode, "idle", "the picker is transient");
  const [x, y] = app.screen([0,0]);
  await app.selectAt(x+3, y);
  assert.deepEqual(Array.from(app.state.guides.anchor), [0, 0]);
  h.node("pick-guide").handlers.click();
  await app.selectAt(...app.screen([1, 2]));
  const [a, b] = app.sessionState().guides.anchor;
  assert(Math.abs(a - 1) < 1e-12 && Math.abs(b - 2) < 1e-12);
  app.state.displayRotation = 90;
  const {ends} = api.guideLines()[0];
  assert(ends.every(([u]) => Math.abs(u - app.screen([1, 2])[0]) < 1e-10));
  app.state.center = [100, 100];
  assert.equal(api.guideLines().length, 0, "an off-screen parallel line is clipped away");
  h.node("guide-origin").handlers.click();
  assert.deepEqual(Array.from(app.state.guides.anchor), [0,0]);
  assert.deepEqual(app.state.boundary, [[0,0], [1,0]]);
});

test("align a selected trace without moving the viewport center or altering the pattern", () => {
  const {h, app, api, check} = setup();
  check("show-guides", true);
  const alpha = Math.atan(Math.SQRT2);
  app.setPattern({...fixture(0), guides: [
    {grain:0, family:"111", plane:"(1 −1 1)", direction:"[1 −1 −2]", vector:[-Math.cos(alpha), -Math.sin(alpha)]},
  ]});
  const [a, b] = app.state.center = [1.5, 1.2];
  app.state.guides.anchor = [.1, .2];
  const original = JSON.stringify(app.sessionState());
  app.updateSummary();
  h.node("align-horizontal").handlers.click();
  assert(Math.abs(app.state.displayRotation + alpha * 180/Math.PI) < 1e-10);
  const r = api.plotRect();
  const [x, y] = app.screen([a, b]);
  assert(Math.abs(x - r.left - r.width/2) < 1e-9 && Math.abs(y - r.top - r.height/2) < 1e-9);
  const ends = api.guideLines()[0].ends;
  assert(Math.abs(ends[0][1] - ends[1][1]) < 1e-10);
  assert.equal(JSON.stringify({...app.sessionState(), display_rotation:0}), original);
  assert(app.currentPattern());
  check("guide-0-111", false);
  assert(h.node("align-vertical").disabled);
  assert.match(h.node("guide-hint").textContent, /Select a family/);
});

test("GB alignment works without guides and turns by the nearest equivalent angle", () => {
  const {h, app} = setup();
  app.state.boundary = [[1,0],[1,0]];
  app.updateSummary();
  assert(h.node("align-vertical").disabled);
  app.state.boundary = [[1,0],[2,-1]];
  app.state.displayRotation = 179;
  app.updateSummary();
  assert.equal(h.node("align-target").value, "GB");
  h.node("align-horizontal").handlers.click();
  assert.equal(app.state.displayRotation, -135);
  h.node("align-vertical").handlers.click();
  assert.equal(app.state.displayRotation, 135);
  assert.deepEqual(app.state.boundary, [[1,0],[2,-1]]);
});
