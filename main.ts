// Nonogram solver v1 — own implementation.
// Exact line solving (forward/backward placement DP) + propagation to a fixed
// point + probing + depth-first search over single cells, all budgeted in
// integer work units (line solves), never the clock. Deterministic: fixed
// iteration orders, fixed budgets, no Math.random, no Date.
// Reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0, F = 1, E = 2;

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// One line solved exactly: every placement of the blocks consistent with the
// known cells is weighed; cells every placement agrees on are written to out.
// Returns false when no placement fits.
function solveLine(line, clue, out) {
  const L = line.length, k = clue.length;
  const preE = new Int32Array(L + 1), preF = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === E ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === F ? 1 : 0);
  }
  const noE = (a, b) => preE[b] - preE[a] === 0;
  const noF = (a, b) => preF[b] - preF[a] === 0;
  const W = L + 1;
  const fwd = new Uint8Array((k + 1) * W);
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (fwd[j * W + i - 1] && line[i - 1] !== F) ok = 1;
      else {
        const s = i - len;
        if (s >= 0 && noE(s, i)) {
          if (j === 1) ok = fwd[s] ? 1 : 0;
          else if (s >= 1 && line[s - 1] !== F && fwd[(j - 1) * W + s - 1]) ok = 1;
        }
      }
      fwd[j * W + i] = ok;
    }
  }
  if (!fwd[k * W + L]) return false;
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== F && bwd[j * W2 + i + 1]) ok = 1;
      else {
        const e = i + len;
        if (e <= L && noE(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] ? 1 : 0;
          else if (e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1]) ok = 1;
        }
      }
      bwd[j * W2 + i] = ok;
    }
  }
  const canE = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === F) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] && bwd[j * W2 + c + 1]) { canE[c] = 1; break; }
    }
  }
  const mark = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left = j === 0 ? fwd[s] : (s >= 1 && line[s - 1] !== F && fwd[j * W + s - 1]);
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] : (e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1]);
      if (!right) continue;
      mark[s]++; mark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += mark[c];
    const f = run > 0, e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = (f && e) ? U : f ? F : E;
  }
  return true;
}

// Line solving to a fixed point on grid (changed in place). budget is a
// mutable {left} counting line solves. Returns 'solved' | 'stuck' | 'contradiction'.
function propagate(puz, grid, budget) {
  const W = puz.width, H = puz.height;
  const rowDirty = new Uint8Array(H).fill(1);
  const colDirty = new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W), rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H), colOut = new Int8Array(H);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === U) unk++; }
      if (unk === 0) continue;
      if (budget.left <= 0) return 'stuck';
      budget.left--;
      if (!solveLine(rowBuf, puz.rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === U) unk++; }
      if (unk === 0) continue;
      if (budget.left <= 0) return 'stuck';
      budget.left--;
      if (!solveLine(colBuf, puz.cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === U) return 'stuck';
  return verify(puz, grid) ? 'solved' : 'contradiction';
}

function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === F) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(puz, grid) {
  const W = puz.width, H = puz.height;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), puz.rows[y])) return false;
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(lineClue(col), puz.cols[x])) return false;
  }
  return true;
}

// One cell tried one way on a copy, propagated from its row/col only.
function trial(puz, grid, cell, value, budget) {
  const W = puz.width, H = puz.height;
  const g = grid.slice();
  g[cell] = value;
  const dr = new Uint8Array(H), dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1; dc[cell % W] = 1;
  const r = propagateFrom(puz, g, budget, dr, dc);
  return { grid: g, status: r };
}

// propagate() with caller-supplied dirty sets (used by trial).
function propagateFrom(puz, grid, budget, rowDirty, colDirty) {
  const W = puz.width, H = puz.height;
  const rowBuf = new Int8Array(W), rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H), colOut = new Int8Array(H);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === U) unk++; }
      if (unk === 0) continue;
      if (budget.left <= 0) return 'stuck';
      budget.left--;
      if (!solveLine(rowBuf, puz.rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === U) unk++; }
      if (unk === 0) continue;
      if (budget.left <= 0) return 'stuck';
      budget.left--;
      if (!solveLine(colBuf, puz.cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === U) return 'stuck';
  return verify(puz, grid) ? 'solved' : 'contradiction';
}

// Probing: every unknown cell tried both ways; a value that contradicts is
// ruled out, cells both trials agree on are set. Shares the caller's budget
// object and spends at most `cap` of it; exceeding the cap returns 'stuck'
// (grid keeps partial progress). Assumes the grid is already propagated.
function probe(puz, grid, budget, cap) {
  const start = budget.left;
  const spent = () => start - budget.left;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== U) continue;
      const a = trial(puz, grid, cell, F, budget);
      if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
      if (spent() >= cap || budget.left <= 0) return 'stuck';
      const b = trial(puz, grid, cell, E, budget);
      if (spent() >= cap || budget.left <= 0) return 'stuck';
      if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.grid); return 'solved'; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') { grid.set(b.grid); changed = true; }
      else if (b.status === 'contradiction') { grid.set(a.grid); changed = true; }
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === U && a.grid[i] !== U && a.grid[i] === b.grid[i]) { grid[i] = a.grid[i]; changed = true; }
        }
        if (changed) {
          const r = propagate(puz, grid, budget);
          if (r !== 'stuck') return r;
          if (spent() >= cap || budget.left <= 0) return 'stuck';
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

// First unknown cell of the line with the fewest unknown cells.
function branchCell(puz, grid) {
  const W = puz.width, H = puz.height;
  let best = -1, bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0, first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0, first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

// Depth-first search: settle (propagate, then bounded probe) at each node,
// branch on one cell. budget is a shared mutable {left} in line solves.
function dfs(puz, grid, budget, probeCap, depth) {
  let r = propagate(puz, grid, budget);
  if (r !== 'stuck') return r === 'solved' ? grid : null;
  if (budget.left <= 0 || depth > 5000) return null;
  r = probe(puz, grid, budget, probeCap);
  if (r === 'solved') return grid;
  if (r === 'contradiction') return null;
  if (budget.left <= 0) return null;
  const cell = branchCell(puz, grid);
  if (cell < 0) return null;
  for (const v of [F, E]) {
    const g = grid.slice();
    g[cell] = v;
    const s = dfs(puz, g, budget, probeCap, depth + 1);
    if (s) return s;
    if (budget.left <= 0) return null;
  }
  return null;
}

function gridText(puz, grid) {
  const out = [];
  for (let y = 0; y < puz.height; y++) {
    let row = '';
    for (let x = 0; x < puz.width; x++) row += grid[y * puz.width + x] === F ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const GLOBAL_CAP = 400000;
const globalBudget = { left: GLOBAL_CAP };

const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({ id, puz: readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
// Smallest first: bank easy points, give the remaining budget to the big ones.
puzzles.sort((a, b) => (a.puz.width * a.puz.height - b.puz.width * b.puz.height) || (a.id < b.id ? -1 : 1));

for (const { id, puz } of puzzles) {
  const area = puz.width * puz.height;
  const cap = area <= 800 ? 60000 : area <= 2500 ? 250000 : 20000;
  const budget = { left: Math.min(cap, globalBudget.left) };
  // Medium puzzles need full probing at nodes (kit's probe solves i005 in
  // ~76k work); small ones need little; large ones are hopeless for DFS,
  // so only a token probe there (local search handles them in v2).
  const probeCap = area <= 800 ? 2000 : area <= 2500 ? Infinity : 1000;
  const start = budget.left;
  const grid = new Int8Array(area);
  const solved = dfs(puz, grid, budget, probeCap, 0);
  globalBudget.left -= (start - budget.left);
  const out = solved ?? grid;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puz, out));
}
