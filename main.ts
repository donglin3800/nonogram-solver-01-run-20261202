// Nonogram solver: exact DP line propagation, single-cell probing, and
// depth-first search that branches on whole line placements. Written from
// scratch for this bounty. Every puzzle is all-or-nothing (1000 points
// solved, 0 otherwise), so the search is complete: it only stops on a
// deterministic work budget (one unit per exact line solve), never on the
// wall clock, so two executions always write the same bytes.
//
// Method:
//  - Each line is solved exactly with a forward/backward block DP: a cell is
//    forced when every placement consistent with the known cells agrees on
//    it. Propagation runs on a dirty queue of rows and columns until it
//    reaches a fixed point, a contradiction, or a solved grid.
//  - When propagation stalls, the search probes single cells: each unknown
//    cell is tried filled and empty, a contradicting value is ruled out, and
//    cells both trials agree on are forced. Only when probing moves nothing
//    does the search branch, on the line with the fewest consistent
//    placements (counted with a cap), trying each placement in turn, and on
//    a single cell when every line still has many placements.
//  - Work is budgeted by counting exact line solves, never by time: pass one
//    gives every puzzle a small budget, pass two spends the rest on the
//    puzzles that are still unsolved. Each puzzle's answer is written as
//    soon as its pass finishes, so a run cut short by the wall clock still
//    leaves every finished puzzle answered. Unsolved puzzles are answered
//    with their partial grid (unknown cells written empty) so every instance
//    is always answered in the stated format.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const EMPTY = 1;
const FILLED = 2;

// ---------------------------------------------------------------- parsing

function parsePuzzle(text) {
  const lines = text.split('\n');
  while (lines.length && lines[lines.length - 1].trim() === '') lines.pop();
  const head = lines[0].trim().split(/\s+/);
  const width = Number(head[0]);
  const height = Number(head[1]);
  const clue = (s) => {
    const t = s.trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let r = 0; r < height; r++) rows.push(clue(lines[1 + r] ?? '0'));
  for (let c = 0; c < width; c++) cols.push(clue(lines[1 + height + c] ?? '0'));
  return { width, height, rows, cols };
}

function gridText(puzzle, grid) {
  const out = [];
  for (let r = 0; r < puzzle.height; r++) {
    let line = '';
    for (let c = 0; c < puzzle.width; c++) {
      line += grid[r * puzzle.width + c] === FILLED ? '#' : '.';
    }
    out.push(line);
  }
  return out.join('\n') + '\n';
}

function checkSolution(puzzle, grid) {
  const runs = (cells) => {
    const out = [];
    let n = 0;
    for (const v of cells) {
      if (v === FILLED) n++;
      else if (n > 0) { out.push(n); n = 0; }
    }
    if (n > 0) out.push(n);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let r = 0; r < puzzle.height; r++) {
    const cells = [];
    for (let c = 0; c < puzzle.width; c++) cells.push(grid[r * puzzle.width + c]);
    if (!same(runs(cells), puzzle.rows[r])) return false;
  }
  for (let c = 0; c < puzzle.width; c++) {
    const cells = [];
    for (let r = 0; r < puzzle.height; r++) cells.push(grid[r * puzzle.width + c]);
    if (!same(runs(cells), puzzle.cols[c])) return false;
  }
  return true;
}

// ------------------------------------------------------- exact line solver
//
// solveLineInto(line, clues, out): line is an array of UNKNOWN/EMPTY/FILLED
// of exactly the line's length (callers pass a subarray view of the scratch
// buffer: a longer buffer would read stale cells past the line's end).
// not forced) and returns 1 when a cell changed, 0 when nothing changed,
// -1 on contradiction. The DP below is the classic block placement DP:
// F[i][j] = the first j blocks fit in the first i cells; B[i][j] = the last
// j blocks fit in cells i..n-1. A cell can be empty or filled exactly when
// some split of the blocks around it is feasible both ways.

function solveLineInto(line, clues, out, scratch) {
  const n = line.length;
  const k = clues.length;
  // Fast path: a fully known line only needs its runs checked against the
  // clues; nothing can be forced on it any more.
  let unknowns = 0;
  for (let i = 0; i < n; i++) if (line[i] === UNKNOWN) unknowns++;
  if (unknowns === 0) {
    let b = 0;
    let run = 0;
    for (let i = 0; i <= n; i++) {
      const filled = i < n && line[i] === FILLED;
      if (filled) run++;
      else if (run > 0) {
        if (b >= k || clues[b] !== run) return -1;
        b++;
        run = 0;
      }
    }
    if (b !== k) return -1;
    for (let i = 0; i < n; i++) out[i] = line[i];
    return 0;
  }
  const W = k + 1;
  const F = scratch.f; // (n+1) x (k+1), Uint8
  const B = scratch.b; // (n+1) x (k+1), Uint8
  F.fill(0, 0, (n + 1) * W);
  B.fill(0, 0, (n + 1) * W);
  // Prefix counts of cells that cannot be filled / cannot be empty, so a
  // block's span can be tested in O(1).
  const badFill = scratch.badFill; // (n+1): cells equal to EMPTY
  const badEmpty = scratch.badEmpty; // (n+1): cells equal to FILLED
  badFill[0] = 0;
  badEmpty[0] = 0;
  for (let i = 0; i < n; i++) {
    badFill[i + 1] = badFill[i] + (line[i] === EMPTY ? 1 : 0);
    badEmpty[i + 1] = badEmpty[i] + (line[i] === FILLED ? 1 : 0);
  }

  F[0] = 1;
  for (let i = 1; i <= n; i++) {
    const row = i * W;
    const prev = (i - 1) * W;
    const cellEmptyOk = line[i - 1] !== FILLED;
    for (let j = 0; j <= k; j++) {
      let v = 0;
      if (cellEmptyOk && F[prev + j]) v = 1;
      else if (j > 0) {
        const L = clues[j - 1];
        const s = i - L;
        if (s >= 0 && badFill[i] - badFill[s] === 0) {
          if (s === 0) {
            if (j === 1) v = 1;
          } else if (line[s - 1] !== FILLED && F[(s - 1) * W + (j - 1)]) {
            v = 1;
          }
        }
      }
      F[row + j] = v;
    }
  }
  if (!F[n * W + k]) return -1;
  B[n * W] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const row = i * W;
    const next = (i + 1) * W;
    const cellEmptyOk = line[i] !== FILLED;
    for (let j = 0; j <= k; j++) {
      let v = 0;
      if (cellEmptyOk && B[next + j]) v = 1;
      else if (j > 0) {
        const L = clues[k - j];
        const e = i + L;
        if (e <= n && badFill[e] - badFill[i] === 0) {
          if (e === n) {
            if (j === 1) v = 1;
          } else if (line[e] !== FILLED && B[(e + 1) * W + (j - 1)]) {
            v = 1;
          }
        }
      }
      B[row + j] = v;
    }
  }

  // A cell can be empty when some split of the blocks leaves it out.
  const canEmpty = scratch.canEmpty;
  const canFill = scratch.canFill;
  canEmpty.fill(0, 0, n);
  canFill.fill(0, 0, n);
  for (let p = 0; p < n; p++) {
    for (let j = 0; j <= k; j++) {
      if (F[p * W + j] && B[(p + 1) * W + (k - j)]) { canEmpty[p] = 1; break; }
    }
  }
  // A cell can be filled when some block covering it fits with a feasible
  // prefix before it (ending in a separator) and suffix after it. A
  // difference array marks every covered cell in O(1) per valid start.
  const diff = scratch.diff;
  diff.fill(0, 0, n + 1);
  for (let b = 0; b < k; b++) {
    const L = clues[b];
    for (let s = 0; s + L <= n; s++) {
      if (badFill[s + L] - badFill[s] !== 0) continue;
      const pre = s === 0 ? b === 0 : (line[s - 1] !== FILLED && F[(s - 1) * W + b]);
      if (!pre) continue;
      const e = s + L;
      const post = e === n ? (k - b - 1 === 0) : (line[e] !== FILLED && B[(e + 1) * W + (k - b - 1)]);
      if (!post) continue;
      diff[s]++;
      diff[e]--;
    }
  }
  let acc = 0;
  for (let p = 0; p < n; p++) {
    acc += diff[p];
    if (acc > 0) canFill[p] = 1;
  }

  let changed = 0;
  for (let p = 0; p < n; p++) {
    const ce = canEmpty[p];
    const cf = canFill[p];
    if (!ce && !cf) return -1;
    if (line[p] === UNKNOWN) {
      if (ce && !cf) { out[p] = EMPTY; changed = 1; }
      else if (cf && !ce) { out[p] = FILLED; changed = 1; }
      else out[p] = UNKNOWN;
    } else {
      out[p] = line[p];
      if (line[p] === EMPTY && !ce) return -1;
      if (line[p] === FILLED && !cf) return -1;
    }
  }
  return changed;
}

// ------------------------------------------------------------- propagation
//
// Propagate on a dirty queue: solving a line only re-queues the lines that
// cross a cell it changed. The caller presets rowDirty/colDirty with the
// lines that may carry new information (all of them for a fresh grid, only
// the lines crossing a branched cell afterwards); this call consumes them.
// Returns 'solved', 'stuck' or 'contradiction'.

function propagateInner(puzzle, grid, ctx) {
  const { width, height } = puzzle;
  const rowDirty = ctx.rowDirty;
  const colDirty = ctx.colDirty;
  let unknown = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
  // Scratch line buffers, reused so propagation allocates nothing.
  const line = ctx.line;
  const out = ctx.out;
  const scratch = ctx.scratch;
  let guard = 0;
  while (true) {
    if (++guard > 100000) return 'stuck'; // paranoia: the queue always drains
    let anyDirty = false;
    // Rows first, then columns; the order is fixed, so runs agree.
    for (let r = 0; r < height; r++) {
      if (!rowDirty[r]) continue;
      rowDirty[r] = 0;
      anyDirty = true;
      const base = r * width;
      for (let c = 0; c < width; c++) line[c] = grid[base + c];
      const res = solveLineInto(line.subarray(0, width), puzzle.rows[r], out, scratch);
      ctx.work.n++;
      if (res === -1) return 'contradiction';
      if (res === 1) {
        for (let c = 0; c < width; c++) {
          if (out[c] !== grid[base + c]) {
            grid[base + c] = out[c];
            colDirty[c] = 1;
            unknown--;
          }
        }
      }
    }
    for (let c = 0; c < width; c++) {
      if (!colDirty[c]) continue;
      colDirty[c] = 0;
      anyDirty = true;
      for (let r = 0; r < height; r++) line[r] = grid[r * width + c];
      const res = solveLineInto(line.subarray(0, height), puzzle.cols[c], out, scratch);
      ctx.work.n++;
      if (res === -1) return 'contradiction';
      if (res === 1) {
        for (let r = 0; r < height; r++) {
          if (out[r] !== grid[r * width + c]) {
            grid[r * width + c] = out[r];
            rowDirty[r] = 1;
            unknown--;
          }
        }
      }
    }
    if (unknown === 0) return 'solved';
    if (!anyDirty) return 'stuck';
  }
}

// Wrapper: whatever propagateInner leaves flagged is stale for the next
// branch (it returns early on solved/contradiction), so clear both queues
// on every return. Flags only ever matter inside one propagate call.
function propagate(puzzle, grid, ctx) {
  const res = propagateInner(puzzle, grid, ctx);
  ctx.rowDirty.fill(0);
  ctx.colDirty.fill(0);
  return res;
}

// ------------------------------------------------------- placement counting
//
// Count the placements of one line that agree with its known cells, up to
// limit+1 (so anything above limit just reads "many"). Counting reuses the
// same block DP, extended with counts, and is exact below the cap.

function countPlacements(line, clues, limit, scratch) {
  const n = line.length;
  const k = clues.length;
  const W = k + 1;
  const C = scratch.counts; // (n+1) x (k+1), capped counts
  C.fill(0, 0, (n + 1) * W);
  const badFill = scratch.badFill;
  badFill[0] = 0;
  for (let i = 0; i < n; i++) badFill[i + 1] = badFill[i] + (line[i] === EMPTY ? 1 : 0);
  const cap = limit + 1;
  C[0] = 1;
  for (let i = 1; i <= n; i++) {
    const row = i * W;
    const prev = (i - 1) * W;
    const cellEmptyOk = line[i - 1] !== FILLED;
    for (let j = 0; j <= k; j++) {
      let v = 0;
      if (cellEmptyOk) v += C[prev + j];
      if (j > 0) {
        const L = clues[j - 1];
        const s = i - L;
        if (s >= 0 && badFill[i] - badFill[s] === 0) {
          if (s === 0) {
            if (j === 1) v += 1;
          } else if (line[s - 1] !== FILLED) {
            v += C[(s - 1) * W + (j - 1)];
          }
        }
      }
      C[row + j] = v > cap ? cap : v;
    }
  }
  return C[n * W + k];
}

// Enumerate every placement of one line (as a full line of EMPTY/FILLED)
// that agrees with its known cells, up to limit placements. Placements are
// produced in a fixed order: blocks placed as far left as possible first.

function enumPlacements(line, clues, limit, outList) {
  const n = line.length;
  const k = clues.length;
  const cur = new Int8Array(n).fill(EMPTY);
  // Suffix minimum span each remaining block needs, for pruning.
  const minSpan = new Int32Array(k + 1);
  for (let b = k - 1; b >= 0; b--) minSpan[b] = minSpan[b + 1] + clues[b] + 1;
  minSpan[k] = 0;
  let placed = 0;
  const rec = (b, pos) => {
    if (placed >= limit) return;
    if (b === k) {
      // No blocks left: the rest must be empty, and no known filled cell
      // may remain.
      for (let p = pos; p < n; p++) if (line[p] === FILLED) return;
      outList.push(cur.slice());
      placed++;
      return;
    }
    const L = clues[b];
    // Blocks b..k-1 need minSpan[b]-1 cells from here on (blocks plus the
    // separators between them), so the last start is n minus that span.
    const last = n - (minSpan[b] - 1);
    for (let s = pos; s <= last; s++) {
      if (placed >= limit) return;
      // Cells before s (from pos) must be emptyable; block cells fillable.
      let ok = true;
      for (let p = pos; p < s; p++) if (line[p] === FILLED) { ok = false; break; }
      if (ok) {
        for (let p = s; p < s + L; p++) if (line[p] === EMPTY) { ok = false; break; }
      }
      if (!ok) {
        // A known filled cell in the gap, or a known empty cell inside the
        // block, rules this start out; a later start may still work.
      } else {
        for (let p = s; p < s + L; p++) cur[p] = FILLED;
        const next = s + L + 1;
        // The separator after the block must be emptyable when it exists.
        if (s + L >= n || line[s + L] !== FILLED) rec(b + 1, next);
        for (let p = s; p < s + L; p++) cur[p] = EMPTY;
      }
      // A known filled cell at s means no later start can cover it except
      // one starting here, so stop scanning once we pass one.
      if (line[s] === FILLED) break;
    }
  };
  rec(0, 0);
  return outList.length;
}

// ------------------------------------------------------------------- search
//
// Depth-first search with a deterministic work budget. One unit of work is
// one exact line solve, so the budget bounds the total work, never the wall
// clock: two executions always write the same bytes.
//
// At a stuck node the search first probes single cells: each unknown cell
// is tried filled and empty with propagation. A value that contradicts is
// ruled out (the surviving trial's whole grid is adopted); when both
// survive, every cell the two trials agree on is forced. Probing turns
// deep guessing into shallow forcing: it is what lets the big puzzles fall.
// Only when probing forces nothing does the search branch: on the line
// with the fewest consistent placements when that line has few, on its
// placements in turn, and on a single cell when every line still has many
// placements.

function overBudget(budget, ctx) {
  return ctx.work.n - budget.start >= budget.limit;
}

// A line with at most this many placements is probed placement by placement;
// a line with at most PROBE_MAX is probed before branching on it.
const PLACEMENT_CAP = 64;
const PROBE_MAX = 12;

// One probing pass over the unknown cells of a propagated (stuck) grid.
// Returns 'solved' | 'stuck' | 'contradiction' | 'budget' | 'moved'.
// 'moved' means cells were forced or a trial grid adopted, so the caller
// should propagate again; 'stuck' means the pass changed nothing.
function probeCells(puzzle, grid, budget, ctx) {
  const { width, height } = puzzle;
  let moved = false;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    if (overBudget(budget, ctx)) return 'budget';
    const r = (i / width) | 0;
    const c = i % width;
    // Trial A: filled.
    const gA = grid.slice();
    gA[i] = FILLED;
    ctx.rowDirty[r] = 1;
    ctx.colDirty[c] = 1;
    let stA = propagate(puzzle, gA, ctx);
    if (stA === 'solved' && !checkSolution(puzzle, gA)) stA = 'contradiction';
    if (stA === 'solved') { grid.set(gA); return 'solved'; }
    // Trial B: empty.
    const gB = grid.slice();
    gB[i] = EMPTY;
    ctx.rowDirty[r] = 1;
    ctx.colDirty[c] = 1;
    let stB = propagate(puzzle, gB, ctx);
    if (stB === 'solved' && !checkSolution(puzzle, gB)) stB = 'contradiction';
    if (stB === 'solved') { grid.set(gB); return 'solved'; }
    if (stA === 'contradiction' && stB === 'contradiction') return 'contradiction';
    if (stA === 'contradiction') {
      // Filled is impossible: adopt the empty trial's whole grid.
      grid.set(gB);
      moved = true;
      continue;
    }
    if (stB === 'contradiction') {
      grid.set(gA);
      moved = true;
      continue;
    }
    // Both survive: force every cell the two trials agree on.
    let forced = false;
    for (let j = 0; j < grid.length; j++) {
      if (grid[j] !== UNKNOWN) continue;
      const v = gA[j];
      if (v !== UNKNOWN && v === gB[j]) {
        grid[j] = v;
        ctx.rowDirty[(j / width) | 0] = 1;
        ctx.colDirty[j % width] = 1;
        forced = true;
      }
    }
    if (forced) moved = true;
  }
  return moved ? 'moved' : 'stuck';
}

function search(puzzle, grid, budget, ctx, depth = 0) {
  const { width, height } = puzzle;
  const line = ctx.line;
  const scratch = ctx.scratch;
  while (true) {
    if (overBudget(budget, ctx)) return 'budget';
    const status = propagate(puzzle, grid, ctx);
    // A solved leaf is verified outright: if propagation ever called a grid
    // solved that breaks a clue, backtrack instead of trusting it.
    if (status === 'solved') return checkSolution(puzzle, grid) ? 'solved' : 'dead';
    if (status === 'contradiction') return 'dead';
    // Shallow nodes probe single cells before branching: probing is the
    // expensive step, and deep in the tree it forces nothing, so below
    // depth 2 the search branches on a cell directly instead.
    if (depth <= 2) {
      const pr = probeCells(puzzle, grid, budget, ctx);
      if (pr === 'solved') return 'solved';
      if (pr === 'contradiction') return 'dead';
      if (pr === 'budget') return 'budget';
      if (pr === 'moved') continue; // probe forced cells; propagate again
    }
    // First unknown cell, for the cell fallback (and the deep-node branch).
    let firstUnknown = null;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) { firstUnknown = i; break; }
    }
    if (firstUnknown === null) return 'solved'; // no unknowns left after propagation
    if (depth > 2) {
      // Deep node: branch on the first unknown cell, filled first.
      for (const value of [FILLED, EMPTY]) {
        if (overBudget(budget, ctx)) return 'budget';
        const child = grid.slice();
        child[firstUnknown] = value;
        ctx.rowDirty[Math.floor(firstUnknown / width)] = 1;
        ctx.colDirty[firstUnknown % width] = 1;
        const res = search(puzzle, child, budget, ctx, depth + 1);
        if (res === 'solved') { grid.set(child); return 'solved'; }
        if (res === 'budget') return 'budget';
      }
      return 'dead';
    }
    // Stuck: choose the branch line. The placement DP is exact below its
    // cap, so count the placements of every line with unknowns and take the
    // fewest: a line with two placements nearly decides itself. Rows come
    // before columns, top to bottom, left to right, so runs agree.
    let bestKind = -1;
    let bestIndex = -1;
    let bestCount = PLACEMENT_CAP + 1;
    const scanLine = (kind, idx, cells) => {
      let first = -1;
      for (let i = 0; i < cells; i++) {
        if (line[i] === UNKNOWN) { first = i; break; }
      }
      if (first === -1) return;
      const clues = kind === 0 ? puzzle.rows[idx] : puzzle.cols[idx];
      const count = countPlacements(line.subarray(0, cells), clues, PLACEMENT_CAP, scratch);
      if (count < bestCount) { bestCount = count; bestKind = kind; bestIndex = idx; }
    };
    for (let r = 0; r < height; r++) {
      const base = r * width;
      for (let c = 0; c < width; c++) line[c] = grid[base + c];
      scanLine(0, r, width);
      if (bestCount === 2) break;
    }
    if (bestCount !== 2) {
      for (let c = 0; c < width && bestCount !== 2; c++) {
        for (let r = 0; r < height; r++) line[r] = grid[r * width + c];
        scanLine(1, c, height);
      }
    }
    if (bestKind === -1) {
      // Every line has more than PLACEMENT_CAP placements: branch on a
      // single cell, the first unknown in row-major order, filled first.
      const cell = firstUnknown;
      for (const value of [FILLED, EMPTY]) {
        if (overBudget(budget, ctx)) return 'budget';
        const child = grid.slice();
        child[cell] = value;
        // Only this cell's row and column can have learned anything.
        ctx.rowDirty[Math.floor(cell / width)] = 1;
        ctx.colDirty[cell % width] = 1;
        const res = search(puzzle, child, budget, ctx, depth + 1);
        if (res === 'solved') { grid.set(child); return 'solved'; }
        if (res === 'budget') return 'budget';
      }
      return 'dead';
    }
    // The placements of the chosen line, in enumeration order.
    const placements = [];
    if (bestKind === 0) {
      const base = bestIndex * width;
      for (let c = 0; c < width; c++) line[c] = grid[base + c];
      enumPlacements(line.subarray(0, width), puzzle.rows[bestIndex], PLACEMENT_CAP, placements);
    } else {
      for (let r = 0; r < height; r++) line[r] = grid[r * width + bestIndex];
      enumPlacements(line.subarray(0, height), puzzle.cols[bestIndex], PLACEMENT_CAP, placements);
    }
    // Apply one placement to a fresh child and mark the lines that can
    // have learned anything from it: the branched line itself, and the
    // crossing lines of every newly set cell.
    const applyPlacement = (child, placement) => {
      if (bestKind === 0) {
        const base = bestIndex * width;
        for (let c = 0; c < width; c++) child[base + c] = placement[c];
        ctx.rowDirty[bestIndex] = 1;
        for (let c = 0; c < width; c++) if (placement[c] !== grid[base + c]) ctx.colDirty[c] = 1;
      } else {
        for (let r = 0; r < height; r++) child[r * width + bestIndex] = placement[r];
        ctx.colDirty[bestIndex] = 1;
        for (let r = 0; r < height; r++) if (placement[r] !== grid[r * width + bestIndex]) ctx.rowDirty[r] = 1;
      }
    };
    if (bestCount <= PROBE_MAX) {
      // Probe: propagate every placement and keep the survivors.
      const survivors = [];
      for (const placement of placements) {
        if (overBudget(budget, ctx)) return 'budget';
        const child = grid.slice();
        applyPlacement(child, placement);
        const st = propagate(puzzle, child, ctx);
        if (st === 'solved') {
          if (checkSolution(puzzle, child)) { grid.set(child); return 'solved'; }
          // A solved leaf that breaks a clue: discard this placement.
        } else if (st === 'stuck') {
          survivors.push(child);
        }
        // A contradiction discards the placement.
      }
      if (survivors.length === 0) return 'dead';
      // Force every cell the survivors agree on, then propagate again.
      let forced = 0;
      const forcedCells = [];
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const v = survivors[0][i];
        if (v === UNKNOWN) continue;
        let all = true;
        for (let s = 1; s < survivors.length; s++) {
          if (survivors[s][i] !== v) { all = false; break; }
        }
        if (all) {
          grid[i] = v;
          forcedCells.push(i);
          forced++;
        }
      }
      if (forced > 0) {
        for (const i of forcedCells) {
          ctx.rowDirty[Math.floor(i / width)] = 1;
          ctx.colDirty[i % width] = 1;
        }
        continue; // loop back: propagate the forced cells
      }
      // Probing learned nothing new: branch on the survivors' grids,
      // which are already propagated (their next propagate is a no-op).
      for (const child of survivors) {
        if (overBudget(budget, ctx)) return 'budget';
        const res = search(puzzle, child, budget, ctx, depth + 1);
        if (res === 'solved') { grid.set(child); return 'solved'; }
        if (res === 'budget') return 'budget';
      }
      return 'dead';
    }
    // Too many placements to probe: branch on them plainly.
    for (const placement of placements) {
      if (overBudget(budget, ctx)) return 'budget';
      const child = grid.slice();
      applyPlacement(child, placement);
      const res = search(puzzle, child, budget, ctx, depth + 1);
      if (res === 'solved') { grid.set(child); return 'solved'; }
      if (res === 'budget') return 'budget';
    }
    return 'dead';
  }
}

// ------------------------------------------------------------- per-puzzle

function makeCtx(puzzle) {
  const maxSide = Math.max(puzzle.width, puzzle.height);
  const maxBlocks = Math.max(
    ...puzzle.rows.map((c) => c.length),
    ...puzzle.cols.map((c) => c.length),
    1,
  );
  const W = maxBlocks + 1;
  return {
    work: { n: 0 },
    rowDirty: new Uint8Array(puzzle.height),
    colDirty: new Uint8Array(puzzle.width),
    line: new Int8Array(maxSide),
    out: new Int8Array(maxSide),
    scratch: {
      f: new Uint8Array((maxSide + 1) * W),
      b: new Uint8Array((maxSide + 1) * W),
      badFill: new Int32Array(maxSide + 1),
      badEmpty: new Int32Array(maxSide + 1),
      canEmpty: new Uint8Array(maxSide),
      canFill: new Uint8Array(maxSide),
      diff: new Int32Array(maxSide + 1),
      counts: new Int32Array((maxSide + 1) * W),
    },
  };
}

function solvePuzzle(puzzle, nodeBudget) {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const ctx = makeCtx(puzzle);
  // A fresh grid: every line may carry new information.
  ctx.rowDirty.fill(1);
  ctx.colDirty.fill(1);
  const budget = { limit: nodeBudget, start: ctx.work.n };
  const res = search(puzzle, grid, budget, ctx);
  const solved = res === 'solved' && checkSolution(puzzle, grid);
  return { grid, solved };
}

// ------------------------------------------------------------------- main

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(INPUT).sort();
const puzzles = ids.map((id) => ({ id, puzzle: parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8')) }));

// Pass one: a small budget for every puzzle, so an easy set finishes fast.
// Pass two: the remaining budget goes to whatever is still unsolved.
const PASS_ONE_NODES = 15000;
// Pass two is tiered by size: the 40-50 puzzles get a real budget (the
// practice one needed ~73k line solves), while the 60-70 puzzles get only
// a short shot — 600k line solves did not crack either practice big one,
// so a long burn there is time the wall cannot spare.
const PASS_TWO_MEDIUM = 100000;
const PASS_TWO_BIG = 30000;
const done = new Map();
const writeOut = (id, puzzle, grid) => {
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(puzzle, grid));
};
for (const { id, puzzle } of puzzles) {
  const { grid, solved } = solvePuzzle(puzzle, PASS_ONE_NODES);
  done.set(id, { grid, solved });
  writeOut(id, puzzle, grid);
}
for (const { id, puzzle } of puzzles) {
  const entry = done.get(id);
  if (!entry.solved) {
    const big = Math.max(puzzle.width, puzzle.height) > 50;
    const { grid, solved } = solvePuzzle(puzzle, big ? PASS_TWO_BIG : PASS_TWO_MEDIUM);
    done.set(id, { grid, solved });
    writeOut(id, puzzle, grid);
  }
}
