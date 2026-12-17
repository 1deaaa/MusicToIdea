// 推子作用于原谱控制值。统一使用 MIDI 单位，保持力度分层与表情不变。
export const defaults = {volume:100, pan:0, muted:false, solo:false};
export const mixCC = new Map([[7,100],[10,64]]);
export function settings(track) {
  return Object.fromEntries(Object.entries(defaults).map(([k,v]) => [k,track[k] ?? v]));
}

export function mixedValue(track, number, raw) {
  if (number === 7) {
    const pct = track.volume ?? 100;
    raw *= (pct <= 100 ? pct : 100 + (pct-100)*.54)/100;
  } else if (number === 10) raw += track.pan ?? 0;
  return Math.max(0,Math.min(127,Math.round(raw)));
}

export function mixAt(track, at) {
  const state = new Map(mixCC);
  for (const c of track.control_changes || []) {
    if (c.time > at) break;
    if (state.has(c.number)) state.set(c.number,c.value);
  }
  return [...state].map(([k,v]) => [k,mixedValue(track,k,v)]);
}

export function bakeMix(track) {
  const {volume,pan} = settings(track);
  if (volume === 100 && !pan) return;
  const events = track.control_changes ||= [];
  for (const [number,raw] of mixCC) {
    if (number === 7 ? volume === 100 : !pan) continue;
    if (!events.some(c => c.number === number && c.time === 0))
      events.push({time:0,number,value:raw});
    for (const c of events)
      if (c.number === number) c.value = mixedValue(track,number,c.value);
  }
  events.sort((a,b) => a.time-b.time);
  track.volume = 100;
  track.pan = 0;
}

export function planChanges(tracks, rows) {
  if (!Array.isArray(rows) || !rows.length) throw Error("请选择要调整的声部");
  const seen = new Set();
  return rows.map(({track,...changes}) => {
    if (!Number.isInteger(track) || !tracks[track] || seen.has(track)) throw Error("轨号无效或重复");
    seen.add(track);
    if (!Object.keys(changes).length) throw Error("缺少混音设置");
    for (const [key,v] of Object.entries(changes)) {
      const valid = key === "volume" ? Number.isInteger(v) && v >= 0 && v <= 150 :
        key === "pan" ? Number.isInteger(v) && v >= -64 && v <= 63 :
        ["muted","solo"].includes(key) && typeof v === "boolean";
      if (!valid) throw Error("无效的混音设置 " + key);
    }
    if (changes.muted && changes.solo) throw Error("同一轨不能同时静音和独奏");
    if (changes.muted) changes.solo = false;
    if (changes.solo) changes.muted = false;
    return {track, ...changes};
  });
}
