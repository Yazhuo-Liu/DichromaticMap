import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.7/full/pyodide.mjs";

// TEM owns its runtime so an FFT preview never blocks lattice interaction.
// The UI cancels by terminating this worker, including during initialization.
let enginePromise;
let busy = false;

async function engine() {
  if (!enginePromise) {
    enginePromise = (async () => {
      const read = async (url, binary) => {
        const response = await fetch(url);
        if (!response.ok) throw new Error("The TEM numerical files could not be loaded. Check the connection and try again.");
        return binary ? response.arrayBuffer() : response.text();
      };
      const [pyodide, [source, archive]] = await Promise.all([
        loadPyodide().then(async runtime => { await runtime.loadPackage("numpy"); return runtime; }),
        Promise.all([read("./web_bridge.py", false), read("./vendor/dichromatic_map.zip", true)]),
      ]);
      pyodide.FS.writeFile("/dichromatic_map.zip", new Uint8Array(archive));
      pyodide.runPython("import sys; sys.path.insert(0, '/dichromatic_map.zip')");
      pyodide.runPython(source);
      return pyodide;
    })().catch(error => {
      enginePromise = undefined;
      throw error;
    });
  }
  return enginePromise;
}

function copyBuffer(proxy, format, ArrayType) {
  let view;
  try {
    view = proxy.getBuffer(format);
    // WASM memory cannot be transferred. Own one copy and release its view.
    return new ArrayType(view.data).buffer;
  } finally {
    view?.release();
    proxy.destroy();
  }
}

function resultBuffers(pyodide) {
  const payload = pyodide.runPython("web_tem(tem_request)");
  try {
    return {
      width: payload.get("width"), height: payload.get("height"),
      metadata: JSON.parse(payload.get("metadata")),
      intensity: copyBuffer(payload.get("intensity"), "f32", Float32Array),
      npz: copyBuffer(payload.get("npz"), "u8", Uint8Array),
      png: copyBuffer(payload.get("png"), "u8", Uint8Array),
    };
  } finally {
    payload.destroy();
  }
}

self.onmessage = async ({data}) => {
  const id = data?.id;
  if (data?.type !== "simulate" || !Number.isSafeInteger(id) || id < 1) {
    self.postMessage({id, type: "error", message: "Invalid TEM request."});
    return;
  }
  if (busy) {
    self.postMessage({id, type: "error", message: "A TEM preview is already running. Cancel it before starting another."});
    return;
  }
  busy = true;
  let pyodide;
  try {
    self.postMessage({id, type: "progress", stage: "loading"});
    pyodide = await engine();
    pyodide.globals.set("tem_request", JSON.stringify({structure:data.structure, parameters:data.parameters}));
    self.postMessage({id, type: "progress", stage: "calculating"});
    const result = resultBuffers(pyodide);
    self.postMessage({id, type: "result", result}, [result.intensity, result.npz, result.png]);
  } catch (error) {
    self.postMessage({id, type: "error", message: error?.message || String(error)});
  } finally {
    pyodide?.globals.delete("tem_request");
    busy = false;
  }
};
