"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const test = require("node:test");

function harness(options = {}) {
  const messages = [], transfers = [], requests = [], released = [], destroyed = [];
  const arrays = {intensity:new Float32Array([1, 1.25, .5, 2]),
    npz:new Uint8Array([80, 75, 3, 4]), png:new Uint8Array([137, 80, 78, 71])};
  let attempts = 0, runs = 0, numpy = 0;
  const runtime = {
    globals:new Map(), FS:{writeFile() {}},
    async loadPackage(name) { assert.equal(name, "numpy"); numpy++; },
    runPython(code) {
      if (code !== "web_tem(tem_request)") return;
      runs++;
      requests.push(JSON.parse(this.globals.get("tem_request")));
      if (options.failCalculation?.(runs)) throw new Error("Unsupported specimen");
      return {
        get(name) {
          if (name === "width" || name === "height") return 2;
          if (name === "metadata") return JSON.stringify({model:"phase-object", pixel_size_angstrom:[.1, .1]});
          return {
            getBuffer(format) {
              assert.equal(format, name === "intensity" ? "f32" : "u8");
              return {data:arrays[name], release() { released.push(name); }};
            },
            destroy() { destroyed.push(name); },
          };
        },
        destroy() { destroyed.push("payload"); },
      };
    },
  };
  const self = {postMessage(message, transfer = []) { messages.push(message); transfers.push(transfer); }};
  const source = fs.readFileSync(path.join(__dirname, "tem_worker.js"), "utf8").replace(/^import .+\n/gm, "");
  vm.runInNewContext(source, {self, Float32Array, Uint8Array, JSON, Promise,
    async loadPyodide() {
      attempts++;
      if (options.boot) await options.boot;
      if (options.failBoot?.(attempts)) throw new Error("Runtime download failed");
      return runtime;
    },
    async fetch(url) {
      return {ok:!options.failFetch?.(url), text:async () => "bridge source", arrayBuffer:async () => new ArrayBuffer(1)};
    },
  });
  return {self, runtime, messages, transfers, requests, arrays, released, destroyed,
    get attempts() { return attempts; }, get numpy() { return numpy; }, get runs() { return runs; },
    simulate(id = 1) { return self.onmessage({data:{id, type:"simulate", structure:{lattice:"FCC"}, parameters:{pixels:128}}}); },
  };
}

test("TEM transfers owned float and export buffers, releases WASM views and keeps parameters", async () => {
  const h = harness();
  await h.simulate();
  assert.deepEqual(h.messages.map(message => [message.type, message.stage]), [
    ["progress", "loading"], ["progress", "calculating"], ["result", undefined],
  ]);
  const response = h.messages.at(-1);
  assert.equal(response.id, 1);
  assert.equal(response.result.width, 2);
  assert.equal(response.result.height, 2);
  assert.deepEqual([...new Float32Array(response.result.intensity)], [1, 1.25, .5, 2]);
  assert.deepEqual([...new Uint8Array(response.result.npz)], [80, 75, 3, 4]);
  assert.deepEqual([...new Uint8Array(response.result.png)], [137, 80, 78, 71]);
  const transfer = h.transfers.at(-1);
  assert.equal(transfer.length, 3);
  assert.equal(transfer[0], response.result.intensity);
  assert.equal(transfer[1], response.result.npz);
  assert.equal(transfer[2], response.result.png);
  h.arrays.intensity.fill(0); h.arrays.png.fill(0);
  assert.equal(new Float32Array(response.result.intensity)[1], 1.25, "transferred pixels must not alias the WASM heap");
  assert.equal(new Uint8Array(response.result.png)[0], 137);
  assert.deepEqual(h.released, ["intensity", "npz", "png"]);
  assert.deepEqual(h.destroyed, ["intensity", "npz", "png", "payload"]);
  assert.deepEqual(h.requests, [{structure:{lattice:"FCC"}, parameters:{pixels:128}}]);
  assert.equal(h.runtime.globals.has("tem_request"), false);
  await h.simulate(2);
  assert.equal(h.attempts, 1, "a later preview reuses the initialized dedicated runtime");
  assert.equal(h.numpy, 1);
});

test("a second TEM request cannot replace the first snapshot during initialization", async () => {
  let resolve;
  const boot = new Promise(done => { resolve = done; });
  const h = harness({boot});
  const first = h.simulate(1);
  await h.simulate(2);
  assert.equal(h.messages.find(message => message.id === 2).type, "error");
  assert.match(h.messages.find(message => message.id === 2).message, /already running/);
  resolve(); await first;
  assert.equal(h.runs, 1);
  assert.equal(h.messages.filter(message => message.id === 1 && message.type === "result").length, 1);
});

test("TEM startup and calculation errors settle their request and allow retry", async () => {
  const h = harness({failBoot:attempt => attempt === 1, failCalculation:run => run === 1});
  await h.simulate(1);
  assert.match(h.messages.at(-1).message, /Runtime download failed/);
  await h.simulate(2);
  assert.match(h.messages.at(-1).message, /Unsupported specimen/);
  assert.equal(h.runtime.globals.has("tem_request"), false);
  await h.simulate(3);
  assert.equal(h.messages.at(-1).type, "result");
  assert.equal(h.messages.at(-1).id, 3);
  assert.equal(h.attempts, 2);
});

test("missing numerical assets and invalid messages never enter TEM calculation", async () => {
  const h = harness({failFetch:url => url.endsWith(".zip")});
  await h.simulate();
  assert.match(h.messages.at(-1).message, /numerical files could not be loaded/);
  assert.equal(h.runs, 0);
  for (const data of [{id:2,type:"render"}, {id:0,type:"simulate"}, {id:NaN,type:"simulate"}, null]) {
    await h.self.onmessage({data});
    assert.equal(h.messages.at(-1).type, "error");
    assert.match(h.messages.at(-1).message, /Invalid TEM request/);
  }
  assert.equal(h.attempts, 1);
});
