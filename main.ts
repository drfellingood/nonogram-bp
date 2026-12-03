// A nonogram solver: belief propagation guides a search that repairs its own mistakes.
//
// Each line weighs every placement of its blocks by what the crossing lines believe of each cell (a weighted
// line solve). That one pass gives the cells the line forces (exact line solving) and, for every other cell,
// the line's message: how likely the line alone makes it filled. A line is solved again only when a forced
// cell or a message that moved by more than EPS reaches it (residual belief propagation).
//
// The random puzzles of this contest have many solutions, so the search builds one: it takes the cells the
// beliefs are sure of in a sweep order (rows or columns, from either end), else the surest cell, and
// propagates. When neither value of a cell fits, it frees a window of the search's own cells around it,
// wider where conflicts keep returning, and goes on. Each attempt has a work budget; a failed attempt starts
// over in another sweep direction (and later with noise) on a larger budget. Every limit counts work, never
// time, so two runs write the same bytes.
//
// Cells: 0 unknown, 1 filled, 2 empty. Lines 0..h-1 are rows, h..h+w-1 columns.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Tuning constants, fixed: nothing is read from the environment but the kit's two directories.
const env = (k, d) => d;
const CLAMP = env('CLAMP', 0.001); // the least share a prior may claim
const R0 = env('R0', 8); // the repair window's first radius
const MODE = env('MODE', 2); // take sure cells in sweep order
const LAM = env('LAM', 0.1);
const TH = env('TH', 0.07); // a belief within TH of 0 or 1 is sure
const NOISE = env('NOISE', 1); // noise on the choice from the fifth attempt on
const GROW = env('GROW', 1.5); // each attempt's budget over the last one's
const EPS = env('EPS', 0.02); // a message that moves by more than this wakes its crossing line
const CAP = env('CAP', 3); // line solves per decision, in units of the line count
const MAXN = 72;
const MAXK = 40;

// Work arrays of the line solve, allocated once.
const we = new Float64Array(MAXN);
const wf = new Float64Array(MAXN);
const pf = new Float64Array(MAXN + 1);
const eb = new Int32Array(MAXN + 1);
const F = new Float64Array((MAXK + 1) * (MAXN + 1));
const B = new Float64Array((MAXK + 1) * (MAXN + 2));
const cover = new Float64Array(MAXN + 1);
const count = new Int32Array(MAXN + 1);

/**
 * Weighted line solve of `clue` over the n cells of `line`, each unknown cell weighted by prior[i], its chance
 * of being filled. Writes forced values to out and each cell's extrinsic message (the line's own evidence, the
 * prior divided out) to msg. Returns false when no placement fits.
 */
function solveLine(line, n, clue, prior, out, msg) {
  const k = clue.length;
  const N = n + 1;
  const M = n + 2;
  pf[0] = 1;
  eb[0] = 0;
  for (let i = 0; i < n; i++) {
    const p = Math.min(1 - CLAMP, Math.max(CLAMP, prior[i]));
    const v = line[i];
    wf[i] = v === 1 ? 1 : v === 2 ? 0 : p;
    we[i] = v === 2 ? 1 : v === 1 ? 0 : 1 - p;
    pf[i + 1] = pf[i] * (v === 2 ? 1 : wf[i]);
    eb[i + 1] = eb[i] + (v === 2 ? 1 : 0);
  }
  F[0] = 1;
  for (let i = 1; i <= n; i++) F[i] = F[i - 1] * we[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const row = j * N;
    const prev = (j - 1) * N;
    F[row] = 0;
    for (let i = 1; i <= n; i++) {
      let v = F[row + i - 1] * we[i - 1];
      const s = i - len;
      if (s >= 0 && eb[i] === eb[s]) {
        const left = s === 0 ? (j === 1 ? 1 : 0) : F[prev + s - 1] * we[s - 1];
        if (left !== 0) v += (left * pf[i]) / pf[s];
      }
      F[row + i] = v;
    }
  }
  const Z = F[k * N + n];
  if (!(Z > 0)) return false;
  const last = k * M;
  B[last + n] = 1;
  B[last + n + 1] = 1;
  for (let i = n - 1; i >= 0; i--) B[last + i] = B[last + i + 1] * we[i];
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const row = j * M;
    const next = (j + 1) * M;
    B[row + n] = 0;
    B[row + n + 1] = 0;
    for (let i = n - 1; i >= 0; i--) {
      let v = B[row + i + 1] * we[i];
      const e = i + len;
      if (e <= n && eb[e] === eb[i]) {
        const right = e === n ? (j === k - 1 ? 1 : 0) : we[e] * B[next + e + 1];
        if (right !== 0) v += (pf[e] / pf[i]) * right;
      }
      B[row + i] = v;
    }
  }
  for (let i = 0; i <= n; i++) {
    cover[i] = 0;
    count[i] = 0;
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= n; s++) {
      const e = s + len;
      if (eb[e] !== eb[s]) continue;
      const left = s === 0 ? (j === 0 ? 1 : 0) : F[j * N + s - 1] * we[s - 1];
      if (left === 0) continue;
      const right = e === n ? (j === k - 1 ? 1 : 0) : we[e] * B[(j + 1) * M + e + 1];
      if (right === 0) continue;
      const w = ((left * pf[e]) / pf[s]) * right;
      cover[s] += w;
      cover[e] -= w;
      count[s]++;
      count[e]--;
    }
  }
  let c = 0;
  let cnt = 0;
  for (let i = 0; i < n; i++) {
    c += cover[i];
    cnt += count[i];
    let ew = 0;
    if (line[i] !== 1) {
      for (let j = 0; j <= k; j++) ew += F[j * N + i] * B[j * M + i + 1];
      ew *= we[i];
    }
    const canFill = cnt > 0;
    const canEmpty = ew > 0;
    if (!canFill && !canEmpty) return false;
    const o = line[i] !== 0 ? line[i] : !canEmpty ? 1 : !canFill ? 2 : 0;
    out[i] = o;
    if (o !== 0) {
      msg[i] = o === 1 ? 1 : 0;
      continue;
    }
    const fw = c > 0 ? c : 0;
    const post = fw / (fw + ew);
    const p = Math.min(1 - CLAMP, Math.max(CLAMP, prior[i]));
    const a = post / p;
    const b = (1 - post) / (1 - p);
    msg[i] = a / (a + b);
  }
  return true;
}

class Puzzle {
  constructor(text) {
    const lines = text.trim().split('\n');
    [this.w, this.h] = lines[0].split(' ').map(Number);
    const clue = (s) => (s.trim() === '0' ? [] : s.trim().split(' ').map(Number));
    this.clues = lines.slice(1, 1 + this.h + this.w).map(clue);
    this.L = this.h + this.w;
    this.work = 0;
    const size = this.w * this.h;
    this.r = new Float64Array(size).fill(0.5);
    this.c = new Float64Array(size).fill(0.5);
    this.buf = new Int8Array(MAXN);
    this.out = new Int8Array(MAXN);
    this.pri = new Float64Array(MAXN);
    this.msg = new Float64Array(MAXN);
    this.queue = new Int32Array(this.L);
    this.queued = new Uint8Array(this.L);
  }
  /**
   * Solve the queued lines until none is left or the cap is reached. Forced cells always queue their
   * crossing line (the cap does not stop exact propagation); moved messages queue it while under the cap.
   * Returns false on a contradiction.
   */
  settle(grid, cap) {
    const { w, h, buf, out, pri, msg, queue, queued, L } = this;
    let head = this.head;
    let tail = this.tail;
    let solves = 0;
    while (this.size > 0) {
      const l = queue[head];
      head = head + 1 === L ? 0 : head + 1;
      this.size--;
      queued[l] = 0;
      const row = l < h;
      const n = row ? w : h;
      const base = row ? l * w : l - h;
      const step = row ? 1 : w;
      const cross = row ? this.c : this.r;
      const own = row ? this.r : this.c;
      for (let i = 0, idx = base; i < n; i++, idx += step) {
        buf[i] = grid[idx];
        pri[i] = cross[idx];
      }
      this.work += n * (this.clues[l].length + 2);
      solves++;
      if (!solveLine(buf, n, this.clues[l], pri, out, msg)) {
        this.head = head;
        this.tail = tail;
        return false;
      }
      const open = solves < cap;
      for (let i = 0, idx = base; i < n; i++, idx += step) {
        const forced = out[i] !== buf[i];
        if (forced) grid[idx] = out[i];
        const moved = Math.abs(own[idx] - msg[i]) > EPS;
        own[idx] = msg[i];
        if (forced || (open && moved)) {
          const x = row ? h + i : i;
          if (!queued[x]) {
            queued[x] = 1;
            queue[tail] = x;
            tail = tail + 1 === L ? 0 : tail + 1;
            this.size++;
          }
        }
      }
    }
    this.head = head;
    this.tail = tail;
    return true;
  }
  reset() {
    this.queued.fill(0);
    this.head = 0;
    this.tail = 0;
    this.size = 0;
  }
  push(l) {
    if (this.queued[l]) return;
    this.queued[l] = 1;
    this.queue[this.tail] = l;
    this.tail = this.tail + 1 === this.L ? 0 : this.tail + 1;
    this.size++;
  }
  /** Set cell idx to v and settle; false on contradiction. */
  decide(grid, idx, v, cap) {
    grid[idx] = v;
    this.reset();
    this.push(Math.floor(idx / this.w));
    this.push(this.h + (idx % this.w));
    return this.settle(grid, cap);
  }
  rand() {
    let x = this.seed;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.seed = x >>> 0;
    return this.seed / 4294967296;
  }
  /** The order the confident cells are taken in: by rows or by columns, from either end. */
  key(idx) {
    const { w, h } = this;
    const x = idx % w;
    const y = (idx - x) / w;
    const o = this.orient;
    const k = o < 2 ? idx : x * h + y;
    return o % 2 ? w * h - 1 - k : k;
  }
  choose(grid) {
    let best = -1;
    let bestScore = -1;
    let bestVal = 1;
    for (let idx = 0; idx < grid.length; idx++) {
      if (grid[idx] !== 0) continue;
      const a = this.r[idx];
      const b = this.c[idx];
      const f = a * b;
      const s = f / (f + (1 - a) * (1 - b));
      let score = Math.abs(s - 0.5);
      if (MODE === 1) score -= LAM * Math.floor(idx / this.w) / this.h;
      else if (MODE === 2) score = score > 0.5 - TH ? 2 - this.key(idx) / grid.length : score;
      if (this.noise && score < 1) score *= 1 + this.noise * this.rand();
      if (score > bestScore) {
        bestScore = score;
        best = idx;
        bestVal = s >= 0.5 ? 1 : 2;
      }
    }
    return [best, bestVal];
  }
  /** Settle every line from scratch; false on contradiction. */
  settleAll(grid, cap) {
    this.reset();
    for (let l = 0; l < this.L; l++) this.push(l);
    return this.settle(grid, cap);
  }
  /** Short attempts with growing budgets, each from a fresh start with its own noise, until one solves. */
  solve(budget) {
    this.restarts = 0;
    this.backtracks = 0;
    let size = env('B0', 4e7);
    for (let a = 0; ; a++) {
      this.seed = 2463534242 + a * 7919;
      this.noise = a < 4 ? 0 : NOISE;
      this.orient = a % 4;
      this.r.fill(0.5);
      this.c.fill(0.5);
      const r = this.attempt(Math.min(budget, this.work + size));
      if (r.done || this.work >= budget) return r.grid;
      this.restarts++;
      size *= GROW;
    }
  }
  attempt(budget) {
    const { w, h } = this;
    let grid = new Int8Array(w * h);
    if (!this.settleAll(grid, 12 * this.L)) return { grid, done: false };
    const root = grid.slice();
    const cap = CAP * this.L;
    const heat = new Float64Array(w * h); // conflicts seen near each cell, fading over time
    for (;;) {
      if (this.work > budget) return { grid, done: false };
      const [idx, val] = this.choose(grid);
      if (idx < 0) return { grid, done: true };
      let g = grid.slice();
      if (this.decide(g, idx, val, cap)) { grid = g; continue; }
      g = grid.slice();
      if (this.decide(g, idx, 3 - val, cap)) { grid = g; continue; }
      // Neither value fits: free a window around the cell, wider where conflicts keep coming back.
      this.backtracks++;
      const x0 = idx % w;
      const y0 = Math.floor(idx / w);
      heat[idx] += 1;
      let R = R0;
      for (;;) {
        let near = 0;
        for (let y = Math.max(0, y0 - R); y <= Math.min(h - 1, y0 + R); y++)
          for (let x = Math.max(0, x0 - R); x <= Math.min(w - 1, x0 + R); x++) near += heat[y * w + x];
        if (near <= R * 0.5 || R >= Math.max(w, h)) break;
        R *= 2;
      }
      for (;;) {
        g = grid.slice();
        for (let y = Math.max(0, y0 - R); y <= Math.min(h - 1, y0 + R); y++)
          for (let x = Math.max(0, x0 - R); x <= Math.min(w - 1, x0 + R); x++) g[y * w + x] = root[y * w + x];
        if (this.settleAll(g, cap)) { grid = g; break; }
        if (R >= Math.max(w, h)) return { grid, done: false };
        R *= 2;
        this.restarts++;
      }
    }
  }
}

export { Puzzle, solveLine };

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
{
  // One work budget for the whole set, shared by size: what a puzzle leaves over goes to the ones after it.
  const ids = readdirSync(I).sort();
  const puzzles = ids.map((id) => new Puzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')));
  let left = env('TOTAL', 2e9);
  let cellsLeft = puzzles.reduce((a, p) => a + p.w * p.h, 0);
  for (let n = 0; n < ids.length; n++) {
    const id = ids[n];
    const p = puzzles[n];
    const share = (left * p.w * p.h) / cellsLeft;
    const g = p.solve(share);
    left -= Math.min(p.work, share);
    cellsLeft -= p.w * p.h;
    const rows = [];
    for (let y = 0; y < p.h; y++) {
      let s = '';
      for (let x = 0; x < p.w; x++) s += g[y * p.w + x] === 1 ? '#' : '.';
      rows.push(s);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
  }
}
