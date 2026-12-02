// Deterministic nonogram solver, written from first principles.
// Exact line solving (forward/backward DP over block placements), constraint
// propagation, probing (try both values of a cell; a contradiction forces the
// other value), and deterministic depth-first backtracking.
// No wall-clock reads anywhere: all work limits are counts of deterministic
// operations, so two runs produce byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Cell states.
const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Deterministic work budgets (counts, never time). These are PER PUZZLE:
// the counters reset before each puzzle so one hard puzzle cannot starve
// the rest of the set. i005, the hardest solved practice puzzle, needs
// ~65,000 line solves; the caps leave ~2x headroom over that.
const MAX_LINE_SOLVES = 120000; // line-solve calls per puzzle
const MAX_SEARCH_NODES = 30000; // DFS branch nodes per puzzle
const TRIAL_LINE_CAP = 60; // line solves allowed inside one probe trial

let lineSolves = 0;
let searchNodes = 0;

// Scratch buffers shared by solveLine / propagate (calls are strictly
// sequential — never re-entrant — so sharing is safe). Max line is 70 cells,
// max blocks 70, so (70+1)*(70+1) covers every DP table.
const SC: {
  A: Uint8Array;
  Bend: Uint8Array;
  S: Uint8Array;
  notFill: Int32Array;
  canFill: Uint8Array;
  canEmpty: Uint8Array;
  diff: Int32Array;
  line: Uint8Array;
  forced: Array<[number, number]>;
  work: number[];
  inWork: Uint8Array;
} = {
  A: new Uint8Array(71 * 71),
  Bend: new Uint8Array(71 * 71),
  S: new Uint8Array(71 * 71),
  notFill: new Int32Array(71),
  canFill: new Uint8Array(71),
  canEmpty: new Uint8Array(71),
  diff: new Int32Array(72),
  line: new Uint8Array(71),
  forced: [],
  work: [],
  inWork: new Uint8Array(71 + 71),
};

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

// Solve one line exactly.
// cells: length n, values UNKNOWN/FILLED/EMPTY.
// Returns false on contradiction; otherwise writes every newly forced cell
// (value FILLED or EMPTY) into `forced` as [index, value] pairs and returns true.
function solveLine(
  n: number,
  clues: number[],
  cells: Uint8Array,
  forced: Array<[number, number]>,
): boolean {
  lineSolves++;
  const k = clues.length;
  const W = k + 1; // stride of the DP tables
  const A = SC.A;
  const Bend = SC.Bend;
  const S = SC.S;
  const notFill = SC.notFill;
  const canFillCell = SC.canFill;
  const canEmptyCell = SC.canEmpty;
  const diff = SC.diff;
  A.fill(0, 0, (n + 1) * W);
  Bend.fill(0, 0, (n + 1) * W);
  S.fill(0, 0, (n + 1) * W);
  canFillCell.fill(0, 0, n);
  canEmptyCell.fill(0, 0, n);
  diff.fill(0, 0, n + 1);

  // Prefix sums of "cannot be filled", for O(1) block-fit checks.
  notFill[0] = 0;
  for (let i = 0; i < n; i++) notFill[i + 1] = notFill[i] + (cells[i] === EMPTY ? 1 : 0);
  const blockFits = (s: number, b: number): boolean => notFill[s + b] - notFill[s] === 0;

  // A[i][j]: first j blocks placed within cells [0, i), cell i-1 empty (or i == 0).
  A[0] = 1;
  // Bend[i][j]: block j-1 ends exactly at cell i-1.
  for (let i = 1; i <= n; i++) {
    const canEmpty = cells[i - 1] !== FILLED;
    for (let j = 0; j <= k; j++) {
      if (j > 0) {
        const b = clues[j - 1]!;
        if (i >= b && A[(i - b) * W + (j - 1)] && blockFits(i - b, b)) {
          Bend[i * W + j] = 1;
        }
      }
      if (canEmpty && (A[(i - 1) * W + j] || Bend[(i - 1) * W + j])) {
        A[i * W + j] = 1;
      }
    }
  }
  if (!A[n * W + k] && !Bend[n * W + k]) return false;

  // S[i][j]: blocks j..k-1 placeable within cells [i, n).
  S[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const canEmpty = cells[i] !== FILLED;
    for (let j = k; j >= 0; j--) {
      let ok = 0;
      if (canEmpty && S[(i + 1) * W + j]) ok = 1;
      if (!ok && j < k) {
        const b = clues[j]!;
        if (i + b <= n && blockFits(i, b)) {
          if (i + b === n) {
            if (j + 1 === k) ok = 1;
          } else if (cells[i + b] !== FILLED && S[(i + b + 1) * W + (j + 1)]) {
            ok = 1;
          }
        }
      }
      S[i * W + j] = ok;
    }
  }

  // Which cells can be filled: sweep every feasible block start, marking
  // coverage with a difference array (O(n*k), not O(n*k*block length)).
  for (let j = 0; j < k; j++) {
    const b = clues[j]!;
    for (let s = 0; s + b <= n; s++) {
      if (!A[s * W + j] || !blockFits(s, b)) continue;
      let afterOk: boolean;
      if (s + b === n) {
        afterOk = j + 1 === k;
      } else {
        afterOk = cells[s + b] !== FILLED && !!S[(s + b + 1) * W + (j + 1)];
      }
      if (!afterOk) continue;
      diff[s]++;
      diff[s + b]--;
    }
  }
  {
    let run = 0;
    for (let p = 0; p < n; p++) {
      run += diff[p];
      if (run > 0) canFillCell[p] = 1;
    }
  }
  // Which cells can be empty: a split of the blocks around the cell. The
  // prefix only needs the first j blocks placed within [0, p) — the last of
  // them may end exactly at p-1, since p itself is the separator.
  for (let p = 0; p < n; p++) {
    if (cells[p] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      const prefixOk = A[p * W + j] || Bend[p * W + j];
      if (prefixOk && S[(p + 1) * W + j]) {
        canEmptyCell[p] = 1;
        break;
      }
    }
  }

  for (let p = 0; p < n; p++) {
    if (cells[p] !== UNKNOWN) continue;
    const f = canFillCell[p] === 1;
    const e = canEmptyCell[p] === 1;
    if (!f && !e) return false; // no placement covers this cell: contradiction
    if (f && !e) forced.push([p, FILLED]);
    else if (e && !f) forced.push([p, EMPTY]);
  }
  return true;
}

// Propagate constraints on `grid` (height x width, row-major) until fixpoint.
// seedRows/seedCols list the lines to process first (null = all lines);
// lines re-enter the work list whenever a crossing line sets one of their cells.
// Returns 0 on success, 1 on contradiction, 2 when `lineCap` line solves
// were spent without reaching fixpoint (inconclusive, deterministic).
function propagate(
  p: Puzzle,
  grid: Uint8Array,
  seedRows: number[] | null,
  seedCols: number[] | null,
  lineCap = Infinity,
): 0 | 1 | 2 {
  const { width, height } = p;
  const line = SC.line;
  const forced = SC.forced;
  // Work list entries: row y -> y, column x -> height + x.
  const work = SC.work;
  work.length = 0;
  const inWork = SC.inWork;
  inWork.fill(0, 0, height + width);
  const enqueue = (code: number): void => {
    if (!inWork[code]) {
      inWork[code] = 1;
      work.push(code);
    }
  };
  if (seedRows === null) {
    for (let y = 0; y < height; y++) enqueue(y);
  } else {
    for (const y of seedRows) enqueue(y);
  }
  if (seedCols === null) {
    for (let x = 0; x < width; x++) enqueue(height + x);
  } else {
    for (const x of seedCols) enqueue(height + x);
  }
  let head = 0;
  let spent = 0;
  while (head < work.length) {
    const code = work[head]!;
    inWork[code] = 0;
    head++;
    const isRow = code < height;
    const idx = isRow ? code : code - height;
    forced.length = 0;
    let n: number;
    let clues: number[];
    if (isRow) {
      n = width;
      clues = p.rows[idx]!;
      for (let x = 0; x < width; x++) line[x] = grid[idx * width + x]!;
    } else {
      n = height;
      clues = p.cols[idx]!;
      for (let y = 0; y < height; y++) line[y] = grid[y * width + idx]!;
    }
    if (lineSolves >= MAX_LINE_SOLVES) return 1;
    if (++spent > lineCap) return 2;
    if (!solveLine(n, clues, line, forced)) return 1;
    for (const [pos, val] of forced) {
      if (isRow) {
        const at = idx * width + pos;
        if (grid[at] === UNKNOWN) {
          grid[at] = val;
          enqueue(height + pos);
        }
      } else {
        const at = pos * width + idx;
        if (grid[at] === UNKNOWN) {
          grid[at] = val;
          enqueue(pos);
        }
      }
    }
  }
  return 0;
}

function countUnknown(grid: Uint8Array): number {
  let c = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) c++;
  return c;
}

// Probe every unknown cell of one line: try both values (each on a copy,
// propagated from the cell's row and column only). A value that contradicts
// forces the other value in the real grid. Returns false on contradiction,
// otherwise the list of forced cell indices (row-major) found.
function probeLine(p: Puzzle, grid: Uint8Array, isRow: boolean, idx: number): number[] | false {
  const { width, height } = p;
  const n = isRow ? width : height;
  const before = grid.slice();
  for (let pos = 0; pos < n; pos++) {
    const at = isRow ? idx * width + pos : pos * width + idx;
    if (grid[at] !== UNKNOWN) continue;
    let fillOk = true;
    let emptyOk = true;
    let goodTrial: Uint8Array | null = null;
    for (const val of [FILLED, EMPTY]) {
      const trial = grid.slice();
      trial[at] = val;
      // A capped trial: 2 means inconclusive (treat the value as possible),
      // only 1 (contradiction) forces the other value.
      const r = propagate(p, trial, isRow ? [idx] : [pos], isRow ? [pos] : [idx], TRIAL_LINE_CAP);
      if (r === 1) {
        if (val === FILLED) fillOk = false;
        else emptyOk = false;
      } else {
        goodTrial = trial;
      }
      if (lineSolves >= MAX_LINE_SOLVES) return false;
    }
    if (!fillOk && !emptyOk) return false;
    if (!fillOk || !emptyOk) {
      // The surviving trial already ran to fixpoint with the forced value,
      // so adopt it wholesale instead of re-propagating.
      grid.set(goodTrial!);
    }
  }
  // All cells this probe changed (probed cell plus its cascade).
  const changed: number[] = [];
  for (let i = 0; i < grid.length; i++) if (grid[i] !== before[i]) changed.push(i);
  return changed;
}

// Count unknowns of one line.
function lineUnknowns(p: Puzzle, grid: Uint8Array, isRow: boolean, idx: number): number {
  const { width, height } = p;
  let u = 0;
  if (isRow) {
    for (let x = 0; x < width; x++) if (grid[idx * width + x] === UNKNOWN) u++;
  } else {
    for (let y = 0; y < height; y++) if (grid[y * width + idx] === UNKNOWN) u++;
  }
  return u;
}

// Pick the most constrained line (fewest unknowns, > 0) that has not been
// probed since the grid last changed. Ties break by row-first, lowest index.
function pickProbeLine(
  p: Puzzle,
  grid: Uint8Array,
  probed: Uint8Array,
): [boolean, number] | null {
  const { width, height } = p;
  let bestU = Infinity;
  let best: [boolean, number] | null = null;
  for (let y = 0; y < height; y++) {
    if (probed[y]) continue;
    const u = lineUnknowns(p, grid, true, y);
    if (u > 0 && u < bestU) {
      bestU = u;
      best = [true, y];
    }
  }
  for (let x = 0; x < width; x++) {
    if (probed[height + x]) continue;
    const u = lineUnknowns(p, grid, false, x);
    if (u > 0 && u < bestU) {
      bestU = u;
      best = [false, x];
    }
  }
  return best;
}

// Probing loop: repeatedly probe the most constrained unprobed line until
// every line has been probed without forcing anything, or the grid is solved.
// Returns false on contradiction.
function probeToFixpoint(p: Puzzle, grid: Uint8Array): boolean {
  const { width, height } = p;
  const probed = new Uint8Array(height + width);
  for (;;) {
    const pick = pickProbeLine(p, grid, probed);
    if (pick === null) return true; // every line probed clean (or grid solved)
    const [isRow, idx] = pick;
    probed[isRow ? idx : height + idx] = 1;
    const r = probeLine(p, grid, isRow, idx);
    if (r === false) return false;
    if (r.length > 0) {
      // Only the forced cells' own row and column can have gained new
      // probe results; other lines' clean probes stay valid. (Missing a
      // force here only weakens probing; search stays complete.)
      for (const at of r) {
        probed[Math.floor(at / width)] = 0;
        probed[height + (at % width)] = 0;
      }
    }
    if (countUnknown(grid) === 0) return true;
    if (lineSolves >= MAX_LINE_SOLVES) return false;
  }
}

// Most constrained line (fewest unknowns, > 0). Ties break by row-first,
// lowest index. Deterministic.
function mostConstrainedLine(p: Puzzle, grid: Uint8Array): [boolean, number] | null {
  const { width, height } = p;
  let bestU = Infinity;
  let best: [boolean, number] | null = null;
  for (let y = 0; y < height; y++) {
    const u = lineUnknowns(p, grid, true, y);
    if (u > 0 && u < bestU) {
      bestU = u;
      best = [true, y];
    }
  }
  for (let x = 0; x < width; x++) {
    const u = lineUnknowns(p, grid, false, x);
    if (u > 0 && u < bestU) {
      bestU = u;
      best = [false, x];
    }
  }
  return best;
}

// Probe-informed branching for one line: trial both values of every unknown
// cell, score each by how much the trials constrain the grid. A trial that
// contradicts forces the other value: adopt the surviving trial grid and
// report 'forced' so the node re-evaluates. Returns false on contradiction.
function probeBranch(
  p: Puzzle,
  grid: Uint8Array,
  isRow: boolean,
  idx: number,
): { at: number; first: number } | 'forced' | false {
  const { width, height } = p;
  const n = isRow ? width : height;
  const unkBefore = countUnknown(grid);
  let bestAt = -1;
  let bestFirst = FILLED;
  let bestMin = -1;
  let bestSum = -1;
  for (let pos = 0; pos < n; pos++) {
    const at = isRow ? idx * width + pos : pos * width + idx;
    if (grid[at] !== UNKNOWN) continue;
    let fillR = 0;
    let emptyR = 0;
    let fillU = unkBefore;
    let emptyU = unkBefore;
    let fillTrial: Uint8Array | null = null;
    let emptyTrial: Uint8Array | null = null;
    for (const val of [FILLED, EMPTY]) {
      const trial = grid.slice();
      trial[at] = val;
      const r = propagate(p, trial, isRow ? [idx] : [pos], isRow ? [pos] : [idx], TRIAL_LINE_CAP);
      if (val === FILLED) {
        fillR = r;
        fillTrial = trial;
        if (r !== 1) fillU = countUnknown(trial);
      } else {
        emptyR = r;
        emptyTrial = trial;
        if (r !== 1) emptyU = countUnknown(trial);
      }
      if (lineSolves >= MAX_LINE_SOLVES) return false;
    }
    if (fillR === 1 && emptyR === 1) return false;
    if (fillR === 1 || emptyR === 1) {
      // Adopt the surviving trial; if it was capped, finish it to fixpoint.
      const survivor = fillR === 1 ? emptyTrial! : fillTrial!;
      const survivorR = fillR === 1 ? emptyR : fillR;
      grid.set(survivor);
      if (survivorR === 2) {
        if (propagate(p, grid, null, null) !== 0) return false;
      }
      return 'forced';
    }
    const fForced = unkBefore - fillU;
    const eForced = unkBefore - emptyU;
    const mn = Math.min(fForced, eForced);
    const sm = fForced + eForced;
    if (mn > bestMin || (mn === bestMin && sm > bestSum)) {
      bestMin = mn;
      bestSum = sm;
      bestAt = at;
      bestFirst = fForced >= eForced ? FILLED : EMPTY;
    }
  }
  if (bestAt < 0) return 'forced'; // line already settled; node loop re-picks
  return { at: bestAt, first: bestFirst };
}

// Depth-first search with propagation, root probing, and probe-informed
// branching. seedRow/seedCol seed the first propagation (null = all lines).
// Returns a solved grid or null when the deterministic budget is exhausted
// / no solution found.
function search(
  p: Puzzle,
  grid: Uint8Array,
  seedRow: number | null,
  seedCol: number | null,
  depth: number,
): Uint8Array | null {
  const { width } = p;
  if (
    propagate(p, grid, seedRow === null ? null : [seedRow], seedCol === null ? null : [seedCol]) !== 0
  ) {
    return null;
  }
  let didRootProbe = false;
  for (;;) {
    if (countUnknown(grid) === 0) return grid;
    if (depth === 0 && !didRootProbe) {
      didRootProbe = true;
      if (!probeToFixpoint(p, grid)) return null;
      continue;
    }
    if (searchNodes >= MAX_SEARCH_NODES || lineSolves >= MAX_LINE_SOLVES) return null;
    const pick = mostConstrainedLine(p, grid);
    if (pick === null) return grid;
    const [isRow, idx] = pick;
    const br = probeBranch(p, grid, isRow, idx);
    if (br === false) return null;
    if (br === 'forced') continue;
    searchNodes++;
    const other = br.first === FILLED ? EMPTY : FILLED;
    for (const val of [br.first, other]) {
      const next = grid.slice();
      next[br.at] = val;
      const solved = search(p, next, Math.floor(br.at / width), br.at % width, depth + 1);
      if (solved) return solved;
      if (searchNodes >= MAX_SEARCH_NODES || lineSolves >= MAX_LINE_SOLVES) return null;
    }
    return null;
  }
}

function solvePuzzle(p: Puzzle): Uint8Array {
  const grid = new Uint8Array(p.width * p.height); // all UNKNOWN
  const solved = search(p, grid, null, null, 0);
  if (solved) return solved;
  // Fallback: best-effort propagation result (unknowns become empty), so the
  // answer file is always well-formed. `grid` was propagated in place by the
  // first search() call before any branching copied it.
  const out = new Uint8Array(p.width * p.height);
  for (let i = 0; i < grid.length; i++) out[i] = grid[i] === FILLED ? FILLED : EMPTY;
  return out;
}

function gridToText(p: Puzzle, grid: Uint8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) {
      row += grid[y * p.width + x] === FILLED ? '#' : '.';
    }
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  lineSolves = 0; // per-puzzle budgets (see above)
  searchNodes = 0;
  const grid = solvePuzzle(puzzle);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridToText(puzzle, grid));
}
