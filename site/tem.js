"use strict";

// This opt-in worker is independent of the live pattern's Python engine.
// Cancelling a preview cannot cancel an angle change, a search or a session.
(() => {
  const node = id => document.getElementById(id);
  const dialog = node("tem-dialog");
  let engine = null, generation = 0, pending = null, result = null, deadline;
  const numeric = id => {
    const raw = node(id).value.trim(), value = raw === "" ? NaN : Number(raw);
    if (!Number.isFinite(value)) throw new Error("Enter a finite value in every microscope setting.");
    return value;
  };
  function parameters() {
    const source = node("tem-source").value;
    return {
      source:source.startsWith("boundary") ? "boundary" : source,
      arrangement:source === "boundary2" ? 2 : 1,
      elements:[node("tem-element-1").value.trim(), node("tem-element-2").value.trim()],
      thickness_angstrom:numeric("tem-thickness"), energy_kev:numeric("tem-energy"),
      defocus_angstrom:numeric("tem-defocus"), cs_mm:numeric("tem-cs"),
      aperture_mrad:numeric("tem-aperture"), pixels:numeric("tem-pixels"),
    };
  }
  function snapshot() {
    viewSize();
    // All coordinates here are physical inputs, not the cached painted atoms.
    // The numerical core regenerates every phase, including hidden layers.
    return JSON.parse(JSON.stringify({
      lattice:[state.lattice, state.lattice2 ?? state.lattice],
      axis:[state.axis, state.axis2 ?? state.axis], scale:state.ratio,
      lattice_constant:state.a0, angle_deg:state.angle,
      width:state.width, height:state.height, center:state.center,
      display_rotation_deg:state.displayRotation,
      deformations:state.deformations, translations:state.translations,
      grain_displacements:state.grainDisplacements, boundary:state.boundary,
    }));
  }
  function busy(value) {
    node("tem-run").disabled = value;
    node("tem-cancel").disabled = !value;
    node("tem-save-png").disabled = value || !result;
    node("tem-save-data").disabled = value || !result;
    node("tem-image").setAttribute("aria-busy", String(value));
  }
  function status(message) { node("tem-status").textContent = message; }
  function stop(message) {
    generation++; pending = null; clearTimeout(deadline);
    if (engine) engine.terminate();
    engine = null; busy(false);
    if (message) status(message + (result ? " The previous displayed result is unchanged." : ""));
  }
  function failed(message) { stop(`TEM preview failed: ${message}. You can retry.`); }
  function draw(value, request) {
    const {width, height, metadata:info} = value;
    if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1 || width > 512 || height > 512)
      throw new Error("Invalid image dimensions from the preview engine");
    const intensity = new Float32Array(value.intensity);
    const range = info.display_range;
    if (intensity.length !== width * height || !intensity.every(Number.isFinite) ||
        !Array.isArray(range) || range.length !== 2 || !range.every(Number.isFinite) || range[1] <= range[0])
      throw new Error("Invalid intensity or display range from the preview engine");
    const target = node("tem-image"), context = target.getContext("2d");
    target.width = width; target.height = height;
    const pixels = context.createImageData(width, height), gain = 255 / (range[1] - range[0]);
    for (let i = 0; i < intensity.length; i++) {
      const gray = Math.max(0, Math.min(255, Math.round((intensity[i] - range[0]) * gain)));
      pixels.data[i * 4] = pixels.data[i * 4 + 1] = pixels.data[i * 4 + 2] = gray;
      pixels.data[i * 4 + 3] = 255;
    }
    context.putImageData(pixels, 0, 0);
    target.hidden = false; node("tem-placeholder").hidden = true;
    result = {...value, request, intensity};
    const p = request.parameters, s = request.structure;
    const specimen = p.source === "grain1" ? `G1 · ${p.elements[0]}` : p.source === "grain2" ? `G2 · ${p.elements[1]}` : `GB arrangement ${p.arrangement} · ${p.elements.join(" / ")}`;
    const dx = s.width * s.lattice_constant / width, dy = s.height * s.lattice_constant / height;
    node("tem-result-info").textContent = [
      `${width} × ${height} pixels · ${dx.toFixed(4)} × ${dy.toFixed(4)} Å/pixel`,
      `Snapshot: ${specimen} · θ ${s.angle_deg.toFixed(4)}°`,
      `Field: ${(s.width * s.lattice_constant).toFixed(3)} × ${(s.height * s.lattice_constant).toFixed(3)} Å · display rotation ${s.display_rotation_deg}°`,
      `${p.energy_kev} keV · thickness ${p.thickness_angstrom} Å · defocus ${p.defocus_angstrom} Å`,
      `Cs ${p.cs_mm} mm · aperture ${p.aperture_mrad} mrad`,
      `Displayed intensity: ${range[0].toPrecision(5)}…${range[1].toPrecision(5)} (raw data retained)`,
    ].join("\n");
    node("tem-result-info").hidden = false;
    node("tem-notes").textContent = (info.warnings || []).join("\n");
    node("tem-notes").hidden = !node("tem-notes").textContent;
    status("Preview complete. This image represents the view and parameters recorded below.");
    let changed = true;
    try { changed = JSON.stringify(parameters()) !== JSON.stringify(request.parameters); } catch (_) { /* An unfinished field is also a changed input. */ }
    if (changed)
      status("Preview complete for the recorded parameters. Settings changed during calculation; simulate again to update.");
  }
  function run(event) {
    event?.preventDefault();
    if (pending) return;
    let payload;
    try {
      if (node("tem-form").reportValidity && !node("tem-form").reportValidity()) return;
      payload = {structure:snapshot(), parameters:parameters()};
      if (payload.parameters.source === "boundary" && payload.structure.boundary.length !== 2)
        throw new Error("First select B1 and B2 using Pick GB in the main view");
    } catch (error) { status(error.message); return; }
    const id = ++generation;
    pending = {id, ...payload}; busy(true);
    status("Preparing the local TEM preview… The main pattern remains usable.");
    try {
      if (!engine) {
        const owner = engine = new Worker("./tem_worker.js", {type:"module"});
        owner.onmessage = ({data}) => {
          if (owner !== engine || !pending || data.id !== pending.id) return;
          if (data.type === "progress") {
            status(data.stage === "loading" ? "Loading the local preview engine for the first calculation…" : "Calculating projected phase contrast…");
          } else if (data.type === "error") failed(data.message);
          else if (data.type === "result") {
            const request = pending;
            try {
              draw(data.result, request); pending = null; clearTimeout(deadline); busy(false);
            } catch (error) { failed(error.message); }
          }
        };
        owner.onerror = event => {
          if (owner !== engine) return;
          event?.preventDefault?.(); failed(event?.message || "The preview worker stopped unexpectedly");
        };
        owner.onmessageerror = () => { if (owner === engine) failed("The preview result could not be transferred"); };
      }
      deadline = setTimeout(() => failed("The preview timed out; try a smaller field or fewer pixels"), 120000);
      engine.postMessage({id, type:"simulate", ...payload});
    } catch (error) { failed(error.message); }
  }
  function save(kind) {
    if (!result || pending) return;
    const png = kind === "png";
    downloadBlob(new Blob([png ? result.png : result.npz],
      {type:png ? "image/png" : "application/octet-stream"}), `dichromatic-hrtem-preview.${kind}`);
  }
  node("tem-open").addEventListener("click", () => {
    if (!dialog.open) dialog.show();
    node("tem-source").focus();
  });
  node("tem-close").addEventListener("click", () => dialog.close());
  dialog.addEventListener("close", () => { stop(pending ? "Preview cancelled." : null); node("tem-open").focus(); });
  dialog.addEventListener("keydown", event => {
    event.stopPropagation();
    if (event.key === "Escape") { event.preventDefault(); dialog.close(); }
  });
  node("tem-cancel").addEventListener("click", () => stop("Preview cancelled."));
  node("tem-form").addEventListener("submit", run);
  for (const kind of ["input", "change"]) node("tem-form").addEventListener(kind, () => {
    if (result && !pending) status("Settings changed. The displayed image and downloads still use the recorded parameters; simulate again to update.");
  });
  node("tem-save-png").addEventListener("click", () => save("png"));
  node("tem-save-data").addEventListener("click", () => save("npz"));
  window.addEventListener("pagehide", () => stop());
})();
