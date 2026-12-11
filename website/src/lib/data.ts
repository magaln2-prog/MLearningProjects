// Build-time data loading. Everything is read from the project folders in the
// repo root, so re-running a project's script and rebuilding updates the site.
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

const REPO = resolve(process.cwd(), '..');

export const GITHUB = 'https://github.com/magaln2-prog/MLearningProjects';
export const tree = (folder: string) => `${GITHUB}/tree/main/${folder}`;

/** Prefix a site-relative path with the configured base (e.g. /MLearningProjects). */
export function url(path: string): string {
  const base = import.meta.env.BASE_URL.replace(/\/$/, '');
  return `${base}/${path.replace(/^\//, '')}`;
}
export const fig = (project: string, file: string) => url(`figures/${project}/${file}`);

export function readText(rel: string): string {
  return readFileSync(resolve(REPO, rel), 'utf8');
}
export function readJson<T = any>(rel: string): T {
  return JSON.parse(readText(rel));
}

/** Minimal CSV parser (handles quoted fields). Numeric-looking cells become numbers. */
export function readCsv(rel: string): Record<string, string | number>[] {
  const lines = readText(rel).trim().split(/\r?\n/);
  const split = (line: string) => {
    const out: string[] = [];
    let cur = '';
    let q = false;
    for (let i = 0; i < line.length; i++) {
      const c = line[i];
      if (q) {
        if (c === '"' && line[i + 1] === '"') { cur += '"'; i++; }
        else if (c === '"') q = false;
        else cur += c;
      } else if (c === '"') q = true;
      else if (c === ',') { out.push(cur); cur = ''; }
      else cur += c;
    }
    out.push(cur);
    return out;
  };
  const header = split(lines[0]);
  return lines.slice(1).map((l) => {
    const cells = split(l);
    const row: Record<string, string | number> = {};
    header.forEach((h, i) => {
      const v = cells[i] ?? '';
      row[h] = v !== '' && !isNaN(Number(v)) ? Number(v) : v;
    });
    return row;
  });
}

export const fmt = {
  pct: (v: number, d = 1) => `${(v * 100).toFixed(d)}%`,
  num: (v: number, d = 2) => v.toFixed(d),
  int: (v: number) => Math.round(v).toLocaleString('en-US'),
};
