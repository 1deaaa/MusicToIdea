import { mixCC, mixedValue } from "./mix_state.js";
// 曲线与音符使用同一秒数时间轴，复制到目标轨时一起移动。
export function expression(track, shift=0) {
  return {
    pitch_bends:(track.pitch_bends || []).map(([t,v]) => [t+shift,v]),
    control_changes:(track.control_changes || []).map(c => ({...c,time:c.time+shift})),
  };
}

export function restoreExpression(synth,ch,track,at,time,muted=false) {
  let bend = 0;
  for (const [t,v] of track.pitch_bends || []) if (t <= at) bend = v;
  synth.pitchWheel(ch,8192+bend,{time});
  const state = new Map([...mixCC,[1,0],[11,127],[64,0]]);
  for (const c of track.control_changes || []) if (c.time <= at) state.set(c.number,c.value);
  if (muted) state.set(64,0);
  for (const [num,v] of state) synth.controllerChange(ch,num,mixedValue(track,num,v),{time});
}

export function scheduleExpression(synth,ch,track,from,to,when) {
  for (const [t,v] of track.pitch_bends || [])
    if (t>from && t<=to) synth.pitchWheel(ch,8192+v,{time:when(t)});
  for (const c of track.control_changes || [])
    if (c.time>from && c.time<=to) synth.controllerChange(ch,c.number,mixedValue(track,c.number,c.value),{time:when(c.time)});
}

// 只覆盖候选实际携带的控制器，并在边界还原原轨状态。
export function mergeExpression(track,incoming,start,end) {
  function overlay(old,points,neutral) {
    if (!points.length) return old;
    const previous = old.filter(([t]) => t < start);
    const after = old.filter(([t]) => t >= end);
    const state = old.filter(([t]) => t < end).at(-1)?.[1] ?? neutral;
    const result = previous.concat(points);
    if (points[0][0] > start && previous.length) {
      result.splice(previous.length,0,[start,previous.at(-1)[1]]);
    }
    if (after[0]?.[0] !== end && result.at(-1)[1] !== state) result.push([end,state]);
    return result.concat(after);
  }
  const old = track.control_changes || [];
  const lane = (rows,k) => rows.filter(c=>c.number===k).map(c=>[c.time,c.value]);
  const keys = new Set(incoming.control_changes.map(c=>c.number));
  const controls = old.filter(c=>!keys.has(c.number));
  for (const k of keys) {
    const values = overlay(lane(old,k),lane(incoming.control_changes,k),mixCC.get(k) ?? ({11:127})[k] ?? 0);
    for (const [time,value] of values) controls.push({number:k,time,value});
  }
  return {
    pitch_bends:overlay(track.pitch_bends || [],incoming.pitch_bends,0),
    control_changes:controls.sort((a,b)=>a.time-b.time),
  };
}
