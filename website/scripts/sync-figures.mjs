// Copies every PNG figure from the project folders into public/figures/<project>/
// so Astro can serve them. Runs automatically before `dev` and `build`.
import { cpSync, existsSync, mkdirSync, readdirSync, rmSync } from 'node:fs';
import { join, resolve } from 'node:path';

const repo = resolve(import.meta.dirname, '..', '..');
const out = resolve(import.meta.dirname, '..', 'public', 'figures');
const projects = [
  ['mnist-pca-knn', 'outputs'],
  ['iris-knn', '.'],
  ['auto-mpg-linear-regression', '.'],
  ['auto-mpg-neural-network', '.'],
];

rmSync(out, { recursive: true, force: true });
let n = 0;
for (const [project, sub] of projects) {
  const src = join(repo, project, sub);
  if (!existsSync(src)) continue;
  mkdirSync(join(out, project), { recursive: true });
  for (const f of readdirSync(src)) {
    if (!f.endsWith('.png')) continue;
    cpSync(join(src, f), join(out, project, f));
    n++;
  }
}
console.log(`sync-figures: copied ${n} figures to public/figures/`);
