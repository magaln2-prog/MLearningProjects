// Tiny dependency-free SVG chart renderer.
// Every chart container carries its spec as JSON in a child <script type="application/json">.
// Marks reference CSS variables (var(--series-1) …) so light/dark switch without re-rendering;
// heatmap fills are interpolated in JS and re-rendered on theme change.

type Fmt = 'pct0' | 'pct1' | 'f1' | 'f2' | 'f3' | 'int' | 'raw';
interface Axis { label?: string; min?: number; max?: number; format?: Fmt; ticks?: number[] }
interface LineSpec {
  type: 'line';
  series: { name: string; color: string; points: [number, number][] }[];
  x: Axis; y: Axis; height?: number; markers?: boolean;
  highlight?: { x: number; label: string };
}
interface BarSpec {
  type: 'bar';
  categories: string[];
  series: { name: string; color: string; values: number[] }[];
  x: Axis;
  ref?: { value: number; label: string };
}
interface HeatSpec {
  type: 'heatmap';
  rows: string[]; cols: string[]; values: number[][];
  rowTitle: string; colTitle: string; showValues?: boolean;
}
type Spec = LineSpec | BarSpec | HeatSpec;

const NS = 'http://www.w3.org/2000/svg';
const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!);

function fmt(v: number, f: Fmt = 'raw'): string {
  switch (f) {
    case 'pct0': return `${Math.round(v * 100)}%`;
    case 'pct1': return `${(v * 100).toFixed(1)}%`;
    case 'f1': return v.toFixed(1);
    case 'f2': return v.toFixed(2);
    case 'f3': return v.toFixed(3);
    case 'int': return Math.round(v).toLocaleString('en-US');
    default: return String(Math.round(v * 1000) / 1000);
  }
}

function niceTicks(min: number, max: number, count = 5): number[] {
  const span = max - min || 1;
  const raw = span / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= count) ?? 10 * mag;
  const out: number[] = [];
  for (let v = Math.ceil(min / step - 1e-9) * step; v <= max + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}

const scale = (d0: number, d1: number, r0: number, r1: number) => (v: number) =>
  r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);

// ---------- tooltip ----------
function tooltip(el: HTMLElement) {
  let tip = el.querySelector<HTMLDivElement>('.tooltip');
  if (!tip) { tip = document.createElement('div'); tip.className = 'tooltip'; el.appendChild(tip); }
  const t = tip;
  return {
    show(html: string, x: number, y: number) {
      t.innerHTML = html;
      t.style.opacity = '1';
      const w = t.offsetWidth, h = t.offsetHeight, W = el.clientWidth;
      let left = x + 14;
      if (left + w > W) left = x - w - 14;
      t.style.left = `${Math.max(0, left)}px`;
      t.style.top = `${Math.max(0, y - h - 10)}px`;
    },
    hide() { t.style.opacity = '0'; },
  };
}
const row = (color: string, name: string, value: string) =>
  `<div class="t-row"><span><i style="background:var(--${color})"></i>${esc(name)}</span><b>${value}</b></div>`;

// ---------- line chart ----------
function renderLine(el: HTMLElement, s: LineSpec) {
  const W = el.clientWidth, H = s.height ?? 280;
  const m = { t: 14, r: 18, b: 46, l: 56 };
  const xs = s.series.flatMap((d) => d.points.map((p) => p[0]));
  const ys = s.series.flatMap((d) => d.points.map((p) => p[1]));
  const x0 = s.x.min ?? Math.min(...xs), x1 = s.x.max ?? Math.max(...xs);
  const y0 = s.y.min ?? Math.min(0, ...ys), y1 = s.y.max ?? Math.max(...ys);
  const X = scale(x0, x1, m.l, W - m.r), Y = scale(y0, y1, H - m.b, m.t);
  const xt = s.x.ticks ?? niceTicks(x0, x1, Math.max(3, Math.floor((W - m.l) / 80)));
  const yt = niceTicks(y0, y1, 5);

  let g = '';
  for (const v of yt) g += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--grid)"/>` +
    `<text x="${m.l - 8}" y="${Y(v)}" dy="0.32em" text-anchor="end" class="tick">${fmt(v, s.y.format)}</text>`;
  for (const v of xt) g += `<text x="${X(v)}" y="${H - m.b + 18}" text-anchor="middle" class="tick">${fmt(v, s.x.format)}</text>`;
  g += `<line x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}" stroke="var(--axis)"/>`;
  if (s.x.label) g += `<text x="${(m.l + W - m.r) / 2}" y="${H - 6}" text-anchor="middle" class="axis-title">${esc(s.x.label)}</text>`;
  if (s.y.label) g += `<text transform="translate(14 ${(m.t + H - m.b) / 2}) rotate(-90)" text-anchor="middle" class="axis-title">${esc(s.y.label)}</text>`;
  if (s.highlight) {
    const hx = X(s.highlight.x);
    g += `<line x1="${hx}" x2="${hx}" y1="${m.t}" y2="${H - m.b}" stroke="var(--axis)"/>` +
      `<text x="${hx + 6}" y="${m.t + 10}" class="tick">${esc(s.highlight.label)}</text>`;
  }
  for (const d of s.series) {
    const path = d.points.map((p, i) => `${i ? 'L' : 'M'}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join('');
    g += `<path d="${path}" fill="none" stroke="var(--${d.color})" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
    if (s.markers) for (const p of d.points)
      g += `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="4" fill="var(--${d.color})" stroke="var(--surface-1)" stroke-width="2"/>`;
  }
  g += `<g class="hover" style="display:none"><line class="xh" y1="${m.t}" y2="${H - m.b}" stroke="var(--text-secondary)" stroke-width="1"/>` +
    s.series.map((d) => `<circle r="5" fill="var(--${d.color})" stroke="var(--surface-1)" stroke-width="2"/>`).join('') + `</g>`;
  g += `<rect class="hit" x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}" fill="transparent"/>`;

  el.querySelector('svg')?.remove();
  el.insertAdjacentHTML('afterbegin', `<svg xmlns="${NS}" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(el.dataset.label ?? '')}">${g}</svg>`);
  const svg = el.querySelector('svg')!, hover = svg.querySelector<SVGGElement>('.hover')!, tip = tooltip(el);
  const xh = hover.querySelector('.xh')!, dots = hover.querySelectorAll('circle');
  const allX = [...new Set(xs)].sort((a, b) => a - b);
  svg.querySelector('.hit')!.addEventListener('pointermove', (e) => {
    const r = svg.getBoundingClientRect(), mx = (e as PointerEvent).clientX - r.left;
    const xv = allX.reduce((best, v) => (Math.abs(X(v) - mx) < Math.abs(X(best) - mx) ? v : best), allX[0]);
    hover.style.display = '';
    xh.setAttribute('x1', String(X(xv))); xh.setAttribute('x2', String(X(xv)));
    let html = `<div class="t-title">${esc(s.x.label ?? 'x')}: ${fmt(xv, s.x.format)}</div>`;
    let topY = H;
    s.series.forEach((d, i) => {
      const p = d.points.find((q) => q[0] === xv);
      if (!p) { dots[i].style.display = 'none'; return; }
      dots[i].style.display = '';
      dots[i].setAttribute('cx', String(X(p[0]))); dots[i].setAttribute('cy', String(Y(p[1])));
      topY = Math.min(topY, Y(p[1]));
      html += row(d.color, d.name, fmt(p[1], s.y.format));
    });
    tip.show(html, X(xv), topY);
  });
  svg.querySelector('.hit')!.addEventListener('pointerleave', () => { hover.style.display = 'none'; tip.hide(); });
}

// ---------- horizontal bar chart (single or grouped) ----------
function renderBar(el: HTMLElement, s: BarSpec) {
  const W = el.clientWidth, n = s.series.length;
  const thick = n > 1 ? 16 : 20, gap = 2, group = n * thick + (n - 1) * gap, pitch = group + 18;
  const labelW = Math.min(W * 0.4, Math.max(...s.categories.map((c) => c.length)) * 7.2 + 14);
  const m = { t: s.ref ? 22 : 8, r: 56, b: s.x.label ? 42 : 24, l: labelW };
  const H = m.t + s.categories.length * pitch + m.b - 6;
  const vals = s.series.flatMap((d) => d.values);
  const d0 = s.x.min ?? Math.min(0, ...vals), d1 = s.x.max ?? Math.max(0, ...vals, s.ref?.value ?? 0);
  const X = scale(d0, d1, m.l + (d0 < 0 ? 40 : 0), W - m.r);
  const zero = X(0);
  let g = '';
  for (const v of niceTicks(d0, d1, Math.max(3, Math.floor((W - m.l) / 90)))) {
    g += `<line x1="${X(v)}" x2="${X(v)}" y1="${m.t - 4}" y2="${H - m.b + 4}" stroke="var(--grid)"/>` +
      `<text x="${X(v)}" y="${H - m.b + 18}" text-anchor="middle" class="tick">${fmt(v, s.x.format)}</text>`;
  }
  if (s.x.label) g += `<text x="${(m.l + W - m.r) / 2}" y="${H - 6}" text-anchor="middle" class="axis-title">${esc(s.x.label)}</text>`;
  s.categories.forEach((c, i) => {
    const top = m.t + i * pitch + 6;
    g += `<text x="${m.l - 12}" y="${top + group / 2}" dy="0.32em" text-anchor="end" class="cat">${esc(c)}</text>`;
    s.series.forEach((d, j) => {
      const v = d.values[i], y = top + j * (thick + gap), x = X(v), r = Math.min(4, Math.abs(x - zero));
      const path = v >= 0
        ? `M${zero},${y}H${x - r}Q${x},${y} ${x},${y + r}V${y + thick - r}Q${x},${y + thick} ${x - r},${y + thick}H${zero}Z`
        : `M${zero},${y}H${x + r}Q${x},${y} ${x},${y + r}V${y + thick - r}Q${x},${y + thick} ${x + r},${y + thick}H${zero}Z`;
      g += `<path d="${path}" fill="var(--${d.color})"/>`;
      g += `<text x="${v >= 0 ? x + 6 : x - 6}" y="${y + thick / 2}" dy="0.32em" text-anchor="${v >= 0 ? 'start' : 'end'}" class="val">${fmt(v, s.x.format)}</text>`;
    });
    g += `<rect class="hitrow" data-i="${i}" x="0" y="${top - 8}" width="${W}" height="${pitch}" fill="transparent"/>`;
  });
  g += `<line x1="${zero}" x2="${zero}" y1="${m.t - 4}" y2="${H - m.b + 4}" stroke="var(--axis)"/>`;
  if (s.ref) {
    const rx = X(s.ref.value);
    g += `<line x1="${rx}" x2="${rx}" y1="${m.t - 6}" y2="${H - m.b + 4}" stroke="var(--text-secondary)" stroke-width="1.5"/>` +
      `<text x="${rx}" y="${m.t - 10}" text-anchor="middle" class="tick">${esc(s.ref.label)}</text>`;
  }
  el.querySelector('svg')?.remove();
  el.insertAdjacentHTML('afterbegin', `<svg xmlns="${NS}" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(el.dataset.label ?? '')}">${g}</svg>`);
  const svg = el.querySelector('svg')!, tip = tooltip(el);
  svg.querySelectorAll<SVGRectElement>('.hitrow').forEach((rect) => {
    rect.addEventListener('pointermove', (e) => {
      const i = Number(rect.dataset.i), r = svg.getBoundingClientRect();
      const html = `<div class="t-title">${esc(s.categories[i])}</div>` +
        s.series.map((d) => row(d.color, d.name, fmt(d.values[i], s.x.format))).join('');
      rect.setAttribute('fill', 'var(--wash)');
      tip.show(html, (e as PointerEvent).clientX - r.left, (e as PointerEvent).clientY - r.top);
    });
    rect.addEventListener('pointerleave', () => { rect.setAttribute('fill', 'transparent'); tip.hide(); });
  });
}

// ---------- heatmap ----------
function hexToRgb(h: string): [number, number, number] {
  const m = h.trim().replace('#', '');
  return [0, 2, 4].map((i) => parseInt(m.slice(i, i + 2), 16)) as [number, number, number];
}
function renderHeat(el: HTMLElement, s: HeatSpec) {
  const css = getComputedStyle(document.documentElement);
  const lo = hexToRgb(css.getPropertyValue('--seq-lo')), hi = hexToRgb(css.getPropertyValue('--seq-hi'));
  const W = el.clientWidth, nr = s.rows.length, nc = s.cols.length;
  const m = { t: 40, l: 78, r: 8, b: 8 };
  const cell = Math.min(nc > 5 ? 44 : 64, Math.floor((W - m.l - m.r) / nc));
  const H = m.t + nr * cell + m.b;
  const max = Math.max(...s.values.flat());
  const rowSums = s.values.map((r) => r.reduce((a, b) => a + b, 0));
  let g = `<text x="${m.l + (nc * cell) / 2}" y="12" text-anchor="middle" class="axis-title">${esc(s.colTitle)}</text>` +
    `<text transform="translate(12 ${m.t + (nr * cell) / 2}) rotate(-90)" text-anchor="middle" class="axis-title">${esc(s.rowTitle)}</text>`;
  s.cols.forEach((c, j) => g += `<text x="${m.l + j * cell + cell / 2}" y="${m.t - 8}" text-anchor="middle" class="tick">${esc(c)}</text>`);
  s.rows.forEach((rname, i) => {
    g += `<text x="${m.l - 8}" y="${m.t + i * cell + cell / 2}" dy="0.32em" text-anchor="end" class="tick">${esc(rname)}</text>`;
    s.cols.forEach((_, j) => {
      const v = s.values[i][j], t = Math.sqrt(v / max);
      const rgb = lo.map((a, k) => Math.round(a + (hi[k] - a) * t));
      const lum = (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) / 255;
      const x = m.l + j * cell, y = m.t + i * cell;
      g += `<rect class="cell" data-i="${i}" data-j="${j}" x="${x + 1}" y="${y + 1}" width="${cell - 2}" height="${cell - 2}" rx="3" fill="rgb(${rgb})"/>`;
      if (s.showValues) g += `<text x="${x + cell / 2}" y="${y + cell / 2}" dy="0.32em" text-anchor="middle" class="cellval" fill="${lum > 0.55 ? '#0b0b0b' : '#ffffff'}">${v}</text>`;
    });
  });
  el.querySelector('svg')?.remove();
  el.insertAdjacentHTML('afterbegin', `<svg xmlns="${NS}" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(el.dataset.label ?? '')}">${g}</svg>`);
  const svg = el.querySelector('svg')!, tip = tooltip(el);
  svg.querySelectorAll<SVGRectElement>('.cell').forEach((c) => {
    c.addEventListener('pointerenter', () => {
      const i = Number(c.dataset.i), j = Number(c.dataset.j), v = s.values[i][j];
      c.setAttribute('stroke', 'var(--text-primary)'); c.setAttribute('stroke-width', '2');
      const r = svg.getBoundingClientRect(), b = c.getBoundingClientRect();
      tip.show(`<div class="t-title">${esc(s.rowTitle)} ${esc(s.rows[i])} → ${esc(s.colTitle)} ${esc(s.cols[j])}</div>` +
        `<div class="t-row"><span>Count</span><b>${v.toLocaleString('en-US')}</b></div>` +
        `<div class="t-row"><span>Share of row</span><b>${((v / rowSums[i]) * 100).toFixed(1)}%</b></div>`,
        b.left - r.left + b.width / 2, b.top - r.top);
    });
    c.addEventListener('pointerleave', () => { c.removeAttribute('stroke'); tip.hide(); });
  });
}

// ---------- boot ----------
function render(el: HTMLElement) {
  const spec = JSON.parse(el.querySelector('script[type="application/json"]')!.textContent!) as Spec;
  if (spec.type === 'line') renderLine(el, spec);
  else if (spec.type === 'bar') renderBar(el, spec);
  else renderHeat(el, spec);
}
function renderAll() { document.querySelectorAll<HTMLElement>('[data-chart]').forEach(render); }

const ro = new ResizeObserver((entries) => {
  for (const e of entries) {
    const el = e.target as HTMLElement, w = Math.round(e.contentRect.width);
    if (el.dataset.w !== String(w)) { el.dataset.w = String(w); render(el); }
  }
});
document.querySelectorAll<HTMLElement>('[data-chart]').forEach((el) => ro.observe(el));
window.addEventListener('themechange', renderAll);
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', renderAll);
