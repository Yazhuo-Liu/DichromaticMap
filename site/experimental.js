"use strict";

// These analyses share crystal coordinates and the ordered GB with use.js.
// Results, display choices and pending jobs never enter the saved model.
class GBExperiment {
  constructor(name) {
    this.name = name;
    $(name + "-run").addEventListener("click", () => this.analyze());
    $(name + "-csv").addEventListener("click", () => {
      const result = this.current();
      if (result) downloadBlob(new Blob([result.csv], {type:"text/csv;charset=utf-8"}), name + ".csv");
    });
    $(name).addEventListener("toggle", () => this.plot());
    $("experimental").addEventListener("toggle", () => this.plot());
  }
  input() {
    return {...boundaryGeometry(), boundary:state.boundary, translations:state.translations,
      grain_displacements:state.grainDisplacements, reference:currentPeriodMatch() || null};
  }
  current() {
    if (!this.job?.result || this.job.key !== JSON.stringify(this.input())) return null;
    return this.job.result;
  }
  clear() {
    this.job = null;
    $(this.name+"-output").classList.add("hidden");
    scheduleDraw();
  }
  update() {
    const input = this.input();
    const blocked = workerFailure ? "Restart the engine first."
      : state.boundary.length !== 2 ? "Define a GB first." : this.check(input);
    if (this.job && (blocked || this.job.key !== JSON.stringify(input))) this.clear();
    $(this.name+"-run").disabled = !!blocked || !!this.job?.pending;
    $(this.name+"-csv").disabled = !this.job?.result;
    $(this.name+"-status").textContent = blocked || this.job?.message || "";
  }
  async analyze() {
    this.update();
    if ($(this.name+"-run").disabled) return;
    this.clear();
    const input = this.input();
    const job = {key:JSON.stringify(input), pending:true, message:"Analyzing…"};
    this.job = job;
    this.update();
    try {
      const result = await request(this.name, input);
      if (this.job !== job || job.key !== JSON.stringify(this.input())) return;
      job.result = result;
      job.message = "";
      $(this.name+"-summary").textContent = result.summary;
      $(this.name+"-output").classList.remove("hidden");
      this.present(result);
      scheduleDraw();
    } catch (error) {
      job.message = boundaryError(error);
    } finally {
      job.pending = false;
      if (this.job === job) this.update();
    }
  }
  plot() {}
  draw() {}
}

function profileAxes(element,left,right,low,high,highlight) {
  const {width,height} = element.getBoundingClientRect();
  if (!width || !height) return null;
  const c = element.getContext("2d"), ratio = devicePixelRatio || 1;
  element.width = Math.round(width*ratio); element.height = Math.round(height*ratio);
  c.setTransform(ratio,0,0,ratio,0,0);
  if (left === right) { left -= .5; right += .5; }
  if (high-low < 1e-12) { low = -.1; high = .1; }
  const unit = 10 ** Math.floor(Math.log10((high-low)/4)) / 2;
  const step = Math.ceil((high-low)/(4*unit)) * unit;
  low = Math.floor(low/step)*step;
  high = Math.ceil(high/step)*step;
  const x = s => 48+(s-left)/(right-left)*(width-78);
  const y = v => height-40-(v-low)/(high-low)*(height-54);
  c.font = "11px Arial"; c.fillStyle = "#374964";
  function line(x1,y1,x2,y2,color) {
    c.beginPath(); c.strokeStyle = color; c.moveTo(x1,y1); c.lineTo(x2,y2); c.stroke();
  }
  for (let i=Math.round(low/step); i<=Math.round(high/step); i++) {
    const v = i*step;
    line(x(left),y(v),x(right),y(v),"#dce4ee");
    c.textAlign = "right"; c.fillText(String(+v.toPrecision(3)), x(left)-6, y(v)+3);
  }
  line(x(left),y(0),x(right),y(0),"#697589");
  c.textAlign = "center";
  for (let i=0; i<=2; i++) {
    const s = left + (right-left)*i/2;
    c.fillText(String(+s.toFixed(3)), x(s), height-21);
  }
  c.fillText("s (a₀)",width/2,height-5);
  if (Number.isFinite(highlight)) line(x(highlight),y(low),x(highlight),y(high),"#e49113");
  return {c,x,y};
}

// A point represents an individual pair. Joining neighbors in s would
// incorrectly imply continuity between unrelated rows or axial layers.
function registryPlot(pairs, selected) {
  const unwrap = $("registry-unwrap").checked;
  const fields = [["t", unwrap?"ut":"dt","#0570b0"], ["n",unwrap?"un":"dn","#c3470c"],
    ["z","dz","#8c45a2"], ["r","distance","#007261"]].filter(([key]) => $("registry-show-"+key).checked);
  let left = Infinity, right = -Infinity, low = 0, high = 0;
  const points = [];
  pairs.forEach((pair,index) => {
    left = Math.min(left, pair.s); right = Math.max(right,pair.s);
    for (const [,key,color] of fields) {
      const value = pair[key];
      if (!Number.isFinite(value)) continue;
      low = Math.min(low,value); high = Math.max(high,value);
      points.push({s:pair.s,value,index,color});
    }
  });
  const axes = profileAxes($("registry-plot"),left,right,low,high,pairs[selected]?.s);
  if (!axes) return [];
  const {c,x,y} = axes;
  for (const point of points) {
    point.x = x(point.s); point.y = y(point.value);
    marker(c,point.x,point.y,2,"o",point.color,point.color,.5);
  }
  for (const point of points) if (point.index === selected)
    marker(c,point.x,point.y,4.5,"o","#bd7500",point.color,1.8);
  return points;
}

class RegistryPanel extends GBExperiment {
  constructor() {
    super("registry");
    for (const id of ["start","length","width","cutoff"])
      $("registry-"+id).addEventListener("input", () => this.update());
    for (const id of ["mode","layer","reference"])
      $("registry-"+id).addEventListener("change", () => this.update());
    for (const id of ["unwrap","show-t","show-n","show-z","show-r"])
      $("registry-"+id).addEventListener("change", () => this.plot());
    $("registry-pair").addEventListener("change", () => this.select());
    $("registry-plot").addEventListener("click", event => {
      const {left, top} = $("registry-plot").getBoundingClientRect();
      let nearest, best = Infinity;
      for (const point of this.points || []) {
        const distance = Math.hypot(event.clientX-left-point.x, event.clientY-top-point.y);
        if (distance < best) { best = distance; nearest = point.index; }
      }
      if (nearest != null) { $("registry-pair").value = String(nearest); this.select(); }
    });
    $("registry-overlay").addEventListener("change", scheduleDraw);
    $("registry-fit").addEventListener("click", () => {
      const result = this.current();
      if (!result) return;
      $("registry-overlay").checked = true;
      this.job.message = fitPoints(result.band) ? "" : "The full band exceeds the 5× field.";
      this.update(); scheduleDraw();
    });
  }
  input() {
    const number = key => {
      const value = $("registry-"+key).value;
      return value.trim() ? Number(value) : NaN;
    };
    const input = super.input();
    if (!$("registry-reference").checked) input.reference = null;
    return {...input, start:number("start"), length:number("length"), width:number("width"),
      cutoff:number("cutoff"), layer:$("registry-layer").value === "" ? null : number("layer"),
      mode:$("registry-mode").value};
  }
  update() {
    const count = grainLayers(0);
    if (count !== this.layerCount) {
      const layer = $("registry-layer");
      const previous = layer.value;
      layer.replaceChildren(new Option("All shared heights",""));
      for (let i=0; i<count; i++) {
        const name = i < 26 ? String.fromCharCode(65+i) : "L"+(i+1);
        layer.add(new Option("G1 "+name,String(i)));
      }
      layer.value = previous !== "" && Number(previous) < count ? previous : "";
      this.layerCount = count;
    }
    const match = currentPeriodMatch();
    const box = $("registry-reference");
    box.disabled = !match;
    if (!match) box.checked = false;
    $("registry-ref-info").textContent = match
      ? "GB repeat · G1 ∶ G2\n" + match.label + "\nOrdered pairing uses its row directions when checked."
      : "GB periodicity supplies an optional reference. Ordered pairing otherwise uses indexed traces.";
    super.update();
  }
  check(input) {
    for (const [field,name] of [["start","Start"],["length","Length"],["width","Half-width"],["cutoff","Max distance"]]) {
      const {min,max} = $("registry-"+field);
      if (!(input[field] >= Number(min) && input[field] <= Number(max)))
        return name + " must be between " + min + " and " + max + " a₀.";
    }
  }
  present({pairs}) {
    const choices = $("registry-pair");
    choices.replaceChildren();
    pairs.forEach((pair,i) => choices.add(new Option(pair.label,String(i))));
    choices.value = "0";
    $("registry-matches").classList.toggle("hidden", !pairs.length);
    if (pairs.length) this.select();
  }
  select() {
    const pair = this.current()?.pairs[Number($("registry-pair").value)];
    if (!pair) return;
    const f = value => Number.isFinite(value) ? value.toPrecision(6) : "—";
    const signed = value => (value > 0 ? "+" : "") + f(value);
    const layer = i => i < 26 ? String.fromCharCode(65+i) : "L"+(i+1);
    $("registry-detail").textContent = [
      pair.id1 + " · " + layer(pair.layer) + "    " + pair.id2 + " · " + layer(pair.layer2),
      "s " + f(pair.s) + " · |d| " + f(pair.distance),
      "dₜ " + signed(pair.dt) + " · dₙ " + signed(pair.dn) + " · dz " + signed(pair.dz),
      "uₜ " + signed(pair.ut) + " · uₙ " + signed(pair.un),
      "Branch " + pair.branch.join(", ") + (pair.branch_tie ? " · branch tie" : "")
        + (pair.tie ? " · nearest tie" : ""),
      "Other candidates: " + (pair.competing.join(", ") || "none"),
    ].join("\n");
    this.plot(); scheduleDraw();
  }
  plot() {
    const result = this.current();
    if (!result?.pairs.length) return;
    const unwrap = $("registry-unwrap").checked;
    $("registry-t").textContent = unwrap ? "uₜ" : "dₜ";
    $("registry-n").textContent = unwrap ? "uₙ" : "dₙ";
    this.points = registryPlot(result.pairs,Number($("registry-pair").value));
  }
  draw(c) {
    if (!$("registry-overlay").checked) return;
    const result = this.current();
    if (!result) return;
    drawPolygon(c,result.band,"#176b6c",[6,4],"#198a8010");
    const selected = Number($("registry-pair").value);
    c.save();
    for (const atom of result.unmatched)
      marker(c,...screen(atom.point),5,"x",state.colors[atom.grain],null,2);
    function arrow(pair, highlight) {
      const [x,y] = screen(pair.p2), [tx,ty] = screen(pair.p1);
      const dx = tx-x, dy = ty-y, length = Math.hypot(dx,dy);
      const color = highlight ? "#ae5100" : "#076b58";
      if (highlight) {
        marker(c,x,y,8,"o","#ae5100",null,2);
        marker(c,tx,ty,10,"o","#ae5100",null,2);
      }
      if (pair.distance < 1e-12) return marker(c,tx,ty,6,"o",color,null,1.5);
      const scale = Math.min(.68,(highlight ? 9 : 6)/length);
      const u = scale*dx, v = scale*dy;
      c.strokeStyle = c.fillStyle = color; c.lineWidth = highlight ? 2.75 : 1.5;
      c.beginPath(); c.moveTo(x,y); c.lineTo(tx,ty); c.stroke();
      c.beginPath(); c.moveTo(tx,ty); c.lineTo(tx-u-v*.52,ty-v+u*.52);
      c.lineTo(tx-u+v*.52,ty-v-u*.52); c.closePath(); c.fill();
    }
    result.pairs.forEach((pair,i) => { if (i !== selected) arrow(pair,false); });
    if (result.pairs[selected]) arrow(result.pairs[selected],true);
    c.restore();
  }
}

const registryPanel = new RegistryPanel();
experiments.push(registryPanel);
registryPanel.update();

class SelectedRepeatPanel extends GBExperiment {
  constructor(name) {
    super(name);
    $(name+"-anchor").addEventListener("change", () => this.update());
  }
  input() {
    return {...super.input(),anchor:Number($(this.name+"-anchor").value)};
  }
  update() {
    const match = currentPeriodMatch();
    $(this.name+"-ref-info").textContent = match
      ? "GB repeat · G1 ∶ G2\n" + match.label
      : "";
    super.update();
  }
  check(input) {
    if (!input.reference) return "Run GB periodicity and select a minimum first.";
  }
}

class PrimaryPanel extends SelectedRepeatPanel {
  constructor() {
    super("primary");
    $("primary-family").addEventListener("input", () => this.update());
    $("primary-plane").addEventListener("change", () => this.showPlanes());
    $("primary-numbers").addEventListener("change", scheduleDraw);
    $("primary-solution").addEventListener("change", () => this.select());
    $("primary-fit").addEventListener("click", () => {
      const result = this.current();
      if (!result) return;
      const {tangent:t, normal:n} = gbPeriod.result;
      const corners = [[0,-1],[result.length,-1],[result.length,1],[0,1]]
        .map(([s,q]) => state.boundary[0].map((v,i) => v + s*t[i] + q*n[i]));
      if ($("primary-plane").value === "off") $("primary-plane").value = "0";
      this.job.message = fitPoints(corners) ? "" : "The full band exceeds the 5× field.";
      this.update(); this.showPlanes();
    });
  }
  input() {
    return {...super.input(),family:$("primary-family").value.trim()};
  }
  check(input) {
    return super.check(input) || (!input.family && "Enter a plane family.");
  }
  present({planes,solutions}) {
    $("primary-traces").classList.toggle("hidden", !planes.length);
    $("primary-plane").replaceChildren(new Option("Off","off"),new Option("All","all"),
      ...planes.map((plane,i) => new Option(plane.label,String(i))));
    $("primary-plane").value = planes.length ? "0" : "off";
    $("primary-solutions").classList.toggle("hidden", !solutions.length);
    $("primary-solution").replaceChildren(...solutions.map((sol,i) => new Option(sol.label,String(i))));
    $("primary-solution").value = "0";
    this.select(); this.showPlanes();
  }
  select() {
    const solution = this.current()?.solutions[Number($("primary-solution").value)];
    $("primary-detail").textContent = solution?.detail || "";
  }
  showPlanes() {
    const result = this.current();
    if (!result) return;
    const choice = $("primary-plane").value;
    const planes = result.planes.filter((_,i) => choice === "all" || String(i) === choice);
    this.job.lines = planes.flatMap(p => p.segments);
    $("primary-hits").textContent = planes.map(p => "(" + p.hkl.join(" ") + ") crossings G1 / G2 · "
      + p.intersections.map(n => n ?? "—").join(" / ")).join("\n");
    scheduleDraw();
  }
  underlay(c) {
    if (!this.current()) return;
    c.save(); c.lineWidth = 1.55; c.globalAlpha = .82;
    for (const line of this.job.lines || []) {
      c.strokeStyle = state.colors[line.grain]; c.setLineDash(line.grain ? [6,4] : []);
      c.beginPath(); c.moveTo(...screen(line.ends[0])); c.lineTo(...screen(line.ends[1])); c.stroke();
    }
    c.restore();
  }
  draw(c) {
    if (!this.current()) return;
    const lines = this.job.lines || [];
    c.save();
    if ($("primary-numbers").checked) {
      const occupied = state.boundary.map(p => {
        const [x,y] = screen(p);
        return {x,y,half:15};
      }), r = plotRect();
      c.font = "bold 11px Arial"; c.textAlign = "center"; c.textBaseline = "middle";
      for (const line of lines) {
        const text = String(line.index), half = 3.5*text.length+2;
        // Prefer opposite ends and omit labels that would overlap neighbors.
        for (const end of [line.grain, 1-line.grain]) {
          const [x0,y0] = screen(line.ends[end]), [x1,y1] = screen(line.ends[1-end]);
          const length = Math.hypot(x0-x1,y0-y1);
          if (length < 4) continue;
          const x = x0 + 9*(x0-x1)/length, y = y0 + 9*(y0-y1)/length;
          if (x < r.left+half || x > r.left+r.width-half || y < r.top+8 || y > r.top+r.height-8) continue;
          if (occupied.some(p => Math.abs(p.x-x)<half+p.half && Math.abs(p.y-y)<15)) continue;
          occupied.push({x,y,half});
          c.fillStyle = "#ffffffec"; c.fillRect(x-half,y-7,2*half,14);
          c.fillStyle = state.colors[line.grain]; c.fillText(text,x,y); break;
        }
      }
    }
    for (const line of lines) if (line.extra && line.hit)
      marker(c,...screen(line.hit),6,"d","#ae1269","#ffd8ef",2);
    c.restore();
  }
}

const primaryPanel = new PrimaryPanel();
experiments.push(primaryPanel);
primaryPanel.update();

// Each wrapped branch is half-open. Never connect two different branches,
// including when the signed phase decreases through a half-integer.
function phaseCurve(axes, samples, field, selected) {
  const {c,x,y} = axes;
  const wrapped = field === "wrapped";
  const color = wrapped ? "#c3470c" : "#0570b0";
  c.strokeStyle = color; c.lineWidth = wrapped ? 1.75 : 2.5;
  c.beginPath();
  let branch;
  for (const row of samples) {
    const next = Math.floor(row.cycles + .5);
    if (branch === undefined || (wrapped && branch !== next)) c.moveTo(x(row.s),y(row[field]));
    else c.lineTo(x(row.s),y(row[field]));
    branch = next;
  }
  c.stroke();
  marker(c,x(selected.s),y(selected[field]),4,"o",color,"white",2);
}

class SecondaryPanel extends SelectedRepeatPanel {
  constructor() {
    super("secondary");
    $("secondary-phase0").addEventListener("input", () => this.update());
    $("secondary-mode").addEventListener("change", () => this.update());
    $("secondary-markers").addEventListener("change",drawPeriodPlot);
    $("secondary-view").addEventListener("click", () => {
      $("experimental").open = true;
      $("gb-periodicity").open = true;
      drawPeriodPlot();
      $("gb-curve").scrollIntoView({block:"center"});
    });
    $("lattice-constant").addEventListener("change", () => this.spacing());
    for (const id of ["drift","wrapped"])
      $("secondary-"+id).addEventListener("change", () => this.plot());
    $("secondary-sample").addEventListener("input", () => this.plot());
    $("secondary-plot").addEventListener("click", event => {
      const result = this.current();
      if (!result || !this.x) return;
      const x = event.clientX - $("secondary-plot").getBoundingClientRect().left;
      let best = Infinity, index = 0;
      result.phase.forEach((row,i) => {
        const d = Math.abs(this.x(row.s)-x);
        if (d < best) { best = d; index = i; }
      });
      $("secondary-sample").value = String(index);
      this.plot();
    });
  }
  input() {
    const text = $("secondary-phase0").value;
    return {...super.input(),mode:$("secondary-mode").value,phase0:text ? Number(text) : NaN,
      max_length:gbPeriod?.result?.lengths.at(-1)};
  }
  check(input) {
    return super.check(input) || (!(input.phase0 >= -10 && input.phase0 <= 10)
      && "Enter a phase from −10 to 10 cycles.");
  }
  returnMarkers() {
    return $("secondary-markers").checked ? this.current()?.markers || [] : [];
  }
  clear() {
    super.clear(); drawPeriodPlot();
  }
  present(result) {
    $("secondary-sample").max = String(result.phase.length-1);
    $("secondary-sample").value = "0";
    this.spacing(); this.plot(); drawPeriodPlot();
  }
  spacing() {
    const spacing = this.current()?.spacing;
    $("secondary-spacing").textContent = spacing == null ? ""
      : "Predicted Λ ≈ " + (spacing*state.a0/10).toPrecision(6) + " nm at a₀ = " + state.a0 + " Å";
  }
  plot() {
    const result = this.current();
    if (!result) return;
    const samples = result.phase;
    const selected = samples[Number($("secondary-sample").value)];
    const fmt = x => x.toPrecision(7);
    $("secondary-detail").textContent = [
      "s " + fmt(selected.s) + " a₀ · " + fmt(selected.cycles) + " cycles",
      "Drift " + fmt(selected.drift) + " · wrapped " + fmt(selected.wrapped) + " a₀",
    ].join("\n");
    const fields = ["drift","wrapped"].filter(key => $("secondary-"+key).checked);
    let low = 0, high = 0;
    for (const row of samples) for (const key of fields) {
      low = Math.min(low,row[key]); high = Math.max(high,row[key]);
    }
    const axes = profileAxes($("secondary-plot"),0,samples.at(-1).s,low,high,selected.s);
    if (!axes) return;
    this.x = axes.x;
    for (const field of fields) phaseCurve(axes,samples,field,selected);
  }
}

const secondaryPanel = new SecondaryPanel();
experiments.push(secondaryPanel);
secondaryPanel.update();

// A selected return defines an actual first edge in each grain. Only an
// explicit transfer copies the two polygons into the editable manual cell.
class SymmetryPreview {
  constructor() {
    $("local-distance").addEventListener("input", () => this.update());
    $("symmetry-choice").addEventListener("change", () => this.select());
    $("symmetry-show").addEventListener("change", scheduleDraw);
    $("symmetry-fit").addEventListener("click", () => this.fit());
    $("symmetry-use").addEventListener("click", () => this.use());
  }
  clear() {
    if (this.job) {
      this.job = null;
      scheduleDraw();
    }
    $("symmetry-options").classList.add("hidden");
    $("symmetry-use").disabled = true;
    $("symmetry-message").textContent = "";
    $("symmetry-fit-hint").textContent = "";
  }
  active(job) {
    return job && job === this.job && job.reference === currentPeriodMatch()
      && job.cutoff === Number($("local-distance").value);
  }
  selected() {
    if (!this.active(this.job)) return null;
    return this.job.result?.candidates[Number($("symmetry-choice").value)] || null;
  }
  update() {
    const reference = currentPeriodMatch();
    if (!reference) {
      if (this.job) this.clear();
      return;
    }
    if (this.active(this.job)) {
      this.updateTransfer();
      return;
    }
    const sameEdge = reference === this.job?.reference;
    const chosenVertices = sameEdge ? this.job.chosenVertices : null;
    this.clear();
    if (!sameEdge && this.transferred) {
      this.transferred = false;
      $("symmetry-show").checked = true;
    }
    const cutoff = Number($("local-distance").value);
    const job = this.job = {reference, cutoff, chosenVertices};
    if (!(cutoff >= .0001 && cutoff <= .5)) {
      $("symmetry-message").textContent = "Enter a local pair distance from 0.0001 to 0.5 a₀.";
      return;
    }
    $("symmetry-message").textContent = "Checking symmetry-related edges…";
    this.compute(job);
  }
  async compute(job) {
    try {
      const result = await request("symmetry_cells", {...periodInput(),reference:job.reference,cutoff:job.cutoff});
      if (!this.active(job)) return;
      job.result = result;
      $("symmetry-message").textContent = result.message;
      if (!result.candidates.length) return;
      const choices = $("symmetry-choice");
      choices.replaceChildren(...result.candidates.map((choice,i) => new Option(choice.label,String(i))));
      // A cutoff change may reorder candidates. Preserve the actual polygons.
      const index = result.candidates.findIndex(c => JSON.stringify(c.vertices) === job.chosenVertices);
      choices.value = String(Math.max(0,index));
      $("symmetry-options").classList.remove("hidden");
      this.select();
    } catch (error) {
      if (this.active(job)) $("symmetry-message").textContent = boundaryError(error);
    }
  }
  select() {
    const cell = this.selected();
    if (!cell) return;
    this.job.chosenVertices = JSON.stringify(cell.vertices);
    $("symmetry-choice").title = cell.label;
    $("symmetry-detail").textContent = cell.summary;
    $("symmetry-fit-hint").textContent = "";
    this.updateTransfer();
    scheduleDraw();
  }
  updateTransfer() {
    const cell = this.selected();
    const reason = !cell ? ""
      : state.manualFit || state.nearCell || uniformStrainBlocked()
        ? "Restore the original unstrained lattices and reset moves before using this cell."
      : state.manual.length ? "Clear the current vertices in Manual common cell first."
      : !cell.eligible ? "Preview only. The cell does not meet the pairing criteria."
      : "";
    $("symmetry-use").disabled = !cell || !!reason;
    $("symmetry-hint").textContent = reason || "Use cell copies both sets of vertices to Manual common cell without applying strain.";
  }
  underlay(c) {
    if (!$("symmetry-show").checked) return;
    const cell = this.selected();
    if (!cell) return;
    drawPolygon(c,cell.vertices[0],state.colors[0],[],null,2.6);
    drawPolygon(c,cell.vertices[1],state.colors[1],[8,5],null,2.2);
  }
  fit() {
    const cell = this.selected();
    if (!cell) return;
    $("symmetry-show").checked = true;
    $("symmetry-fit-hint").textContent = fitPoints(cell.vertices.flat()) ? ""
      : "The cell exceeds the 5× field. Some vertices are outside the view.";
    scheduleDraw();
  }
  async use() {
    this.updateTransfer();
    if ($("symmetry-use").disabled) return;
    const cell = this.selected();
    state.manual = cell.sources.map((source,i) => {
      const endpoints = cell.vertices.map(polygon => polygon[i].slice());
      const position = endpoints[0].map((x,j) => (x+endpoints[1][j])/2);
      return {source, endpoints, position, layer:0, ...(metadata.homophase === false ? {layer2:0} : {})};
    });
    state.manualLocalCutoff = null;
    $("manual-info").dataset.count = "Counting atoms…";
    this.transferred = true;
    $("symmetry-show").checked = false;
    setMode("idle");
    $("manual-panel").open = true;
    $("manual-info").scrollIntoView({block:"nearest"});
    await countManual({preserveVertices:true});
  }
}

const symmetryPreview = new SymmetryPreview();
experiments.push(symmetryPreview);
