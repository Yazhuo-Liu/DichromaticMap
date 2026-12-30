"use strict";

// Keep the core's full sample precision. Highlighted minima come from the
// nearest-site calculation, never by searching for dips in a pixel trace.
class PeriodPlot {
  constructor(result, tolerance) {
    this.result = result;
    this.tolerance = tolerance;
    this.maximum = result.lengths.at(-1);
    this.span = this.maximum;
    this.start = 0;
    this.minimumSpan = .01;
  }
  focus(center, span = this.span) {
    this.span = Math.min(this.maximum, Math.max(this.minimumSpan, span));
    this.start = Math.max(0, Math.min(this.maximum - this.span, center - this.span / 2));
  }
  focusMatch(index) {
    const matches = this.result.matches;
    const l = matches[index].length;
    const previous = matches[index-1]?.length ?? -Infinity;
    const next = matches[index+1]?.length ?? Infinity;
    const radius = Math.min(2, 1.4 * Math.min(l - previous, next - l));
    this.focus(l, 2 * radius);
  }
  inRange(length) {
    return length >= this.start && length <= this.start + this.span;
  }
  nearest(x, y) {
    let distance = Infinity, selected = -1;
    this.result.matches.forEach((match, i) => {
      const [px, py] = this.points[i];
      const d = Math.hypot(x - px, y - py);
      if (this.inRange(match.length) && d < distance) {
        selected = i; distance = d;
      }
    });
    return selected;
  }
  csv() {
    const {lengths, d1, d2, error} = this.result;
    const rows = lengths.map((l, i) => [l, d1[i], d2[i], error[i]].join(","));
    return "length,d1,d2,error\r\n" + rows.join("\r\n") + "\r\n";
  }
  draw(canvas, colors, selected, ratio, show) {
    const {width, height} = canvas.getBoundingClientRect();
    if (!width || !height) return;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const c = canvas.getContext("2d");
    c.setTransform(ratio, 0, 0, ratio, 0, 0);
    c.font = "11px Arial";
    const left = 38, right = width - 23;
    const markers = (show.markers || []).filter(m => this.inRange(m.length));
    const top = markers.length ? 30 : 12, bottom = height - 37;
    const {lengths, d1, d2, error, matches} = this.result;
    const end = this.start + this.span;
    const first = Math.max(0, lengths.findIndex(l => l >= this.start) - 1);
    let last = first, peak = this.tolerance;
    while (last < lengths.length - 1 && lengths[last] < end) last++;
    for (let i = first; i <= last; i++) peak = Math.max(peak, error[i]);
    const unit = 10 ** Math.floor(Math.log10(peak / 4)) / 2;
    const step = Math.ceil(peak / (4 * unit)) * unit;
    const X = l => left + (l - this.start) / this.span * (right - left);
    const Y = d => bottom - d / (step * 4) * (bottom - top);
    const ink = "#374964", teal = "#007261", gray = "#697589";
    const line = (x1,y1,x2,y2,color,thickness=1,dash=[]) => {
      c.strokeStyle = color; c.lineWidth = thickness; c.setLineDash(dash);
      c.beginPath(); c.moveTo(x1,y1); c.lineTo(x2,y2); c.stroke();
    };
    c.fillStyle = ink; c.textAlign = "right";
    for (let i = 0; i <= 4; i++) {
      const y = Y(i * step);
      line(left,y,right,y,i ? "#e0e6ef" : gray);
      c.fillText(String(+(i * step).toPrecision(3)), left - 5, y + 3);
    }
    c.textAlign = "center";
    const ticks = right-left >= 260 && this.span >= .25 ? 4 : 2;
    const digits = this.span >= .25 ? 2 : 3;
    for (let i = 0; i <= ticks; i++) {
      const l = this.start + this.span*i/ticks, x = X(l);
      line(x,top,x,bottom,i ? "#e0e6ef" : gray);
      c.fillText(String(+l.toFixed(digits)), x, bottom+14);
    }
    c.fillText("L (a₀)", (left+right)/2, height-5);
    c.save(); c.beginPath(); c.rect(left, top-1, right-left, bottom-top+2); c.clip();
    // E follows one of the two distances at every L. A solid stroke
    // beneath the thinner dashed curves makes that overlap visible.
    const dense = last - first > 4 * (right - left);
    for (const [enabled, values, color, thickness, dash] of [
      [show.error, error, teal, 2.1, []], [show.d1, d1, colors[0], 1.3, [4,3]], [show.d2, d2, colors[1], 1.3, [2,3]],
    ]) {
      if (!enabled) continue;
      c.globalAlpha = dense && show.error && values !== error ? .35 : 1;
      c.strokeStyle = color; c.lineWidth = dense ? .55 * thickness : thickness; c.setLineDash(dash);
      c.beginPath(); c.moveTo(X(lengths[first]), Y(values[first]));
      for (let i = first+1; i <= last; i++) c.lineTo(X(lengths[i]), Y(values[i]));
      c.stroke();
    }
    c.globalAlpha = 1;
    line(left,Y(this.tolerance),right,Y(this.tolerance),gray,1.5,[5,4]);
    c.restore();
    const labels = [[],[]];
    for (const {length,label} of markers) {
      const x = X(length), color = label === "λ" ? "#963e0d" : "#77289e";
      line(x,top,x,bottom,"#ffffffae",3);
      line(x,top,x,bottom,color,1.6,[5,3]);
      // Neighboring periods can project to one pixel at overview scale.
      const row = labels.findIndex(xs => xs.every(previous => Math.abs(x-previous) >= 22));
      if (row !== -1) {
        labels[row].push(x);
        c.fillStyle = color; c.fillText(label,x,11+row*12);
      }
    }
    c.setLineDash([]);
    this.points = matches.map(match => [X(match.length), Y(match.error)]);
    const dot = (index, size, color) => {
      c.beginPath(); c.arc(...this.points[index],size,0,2*Math.PI);
      c.fillStyle = color; c.fill(); c.strokeStyle = "#fff"; c.lineWidth = 1; c.stroke();
    };
    matches.forEach((m, i) => { if (this.inRange(m.length)) dot(i, 3.4, "#14375c"); });
    if (matches[selected] && this.inRange(matches[selected].length)) {
      dot(selected, 6.8, "#e49113"); dot(selected, 3.5, "#14375c");
    }
  }
}
if (typeof window !== "undefined") window.DichromaticPeriodPlot = PeriodPlot;
if (typeof module !== "undefined") module.exports = PeriodPlot;
