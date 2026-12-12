// 拍位从 1 起算，内部小节索引从 0 起算。与 theory.py 共用四分音符时间轴。
function section(rows, key, value) {
  let lo = 0, hi = rows.length;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (rows[mid][key] <= value + 1e-7) lo = mid;
    else hi = mid;
  }
  return rows[lo];
}

const cache = new WeakMap();
export function timeline(grid = {}) {
  const old = cache.get(grid);
  if (old && old.bpm === grid.bpm && old.steady === grid.steady &&
      old.changes === grid.tempo_changes && old.meters === grid.meters) return old;
  const tempos = [{ t: 0, q: 0, rate: (grid.bpm || 120) / 60 }];
  if (!grid.steady) for (const [t, bpm] of grid.tempo_changes || []) {
    const prev = tempos.at(-1);
    if (bpm > 0 && t >= prev.t) tempos.push({ t, rate: bpm/60, q: prev.q + (t-prev.t)*prev.rate });
  }
  function time(q) {
    const a = section(tempos, "q", q);
    return a.t + (q-a.q)/a.rate;
  }
  function quarter(t) {
    const a = section(tempos, "t", t);
    return a.q + (t-a.t)*a.rate;
  }
  const meters = [{ q: 0, bar: 0, unit: 1, width: grid.beats_per_bar || 4 }];
  for (const [q,num,den] of grid.meters || []) {
    const prev = meters.at(-1);
    if (q < prev.q || num <= 0 || den <= 0) continue;
    const bar = prev.bar + Math.ceil((q-prev.q)/prev.width - 1e-7);
    meters.push({ q, bar, unit: 4/den, width: num*4/den });
  }
  function start(bar) {
    const m = section(meters, "bar", bar);
    return m.q + (bar-m.bar)*m.width;
  }
  function at(t) {
    const q = quarter(Math.max(0,t));
    const m = section(meters, "q", q);
    const bar = m.bar + Math.floor((q-m.q)/m.width + 1e-7);
    return { bar, beat: 1 + Math.floor((q-start(bar))/m.unit + 1e-6), unit: m.unit };
  }
  const result = { at, start, time, quarter, bpm: grid.bpm, steady: grid.steady,
    changes: grid.tempo_changes, meters: grid.meters };
  cache.set(grid, result);
  return result;
}
