import assert from "node:assert/strict";
import { MidiAudioEngine } from "../ui/midi_editor_web/audio_engine.js";

const audio = new MidiAudioEngine();
let stamp = 9.95;
const ctx = audio.ctx = {
  currentTime: 10, state:"running", baseLatency:.01, outputLatency:.04,
  getOutputTimestamp: () => ({contextTime:stamp, performanceTime:performance.now() - 4})
};
audio.isPlaying = true;
audio._anchorCtxTime = 9;
audio._anchorSongTime = 12;
audio.playbackRate = 1.25;
const near = (observed, expected) => assert.ok(Math.abs(observed-expected)<.002, observed+" / "+expected);
near(audio.getPlayheadTime(),13.1925);
stamp = 9.94;
near(audio.getPlayheadTime(),13.1925);

// 调度必须使用原渲染时钟，否则大延迟设备会漏音。
audio.bindCallbacks({getDocument:()=>({duration:30,tracks:[]})});
audio._lastScheduledSongTime = 13;
audio._schedulerTick();
near(audio._lastScheduledSongTime,13.425);
ctx.currentTime = 11;
ctx.getOutputTimestamp = () => ({contextTime:0, performanceTime:0});
near(audio.getPlayheadTime(),14.4375);
ctx.currentTime = 12;
ctx.getOutputTimestamp = undefined;
near(audio.getPlayheadTime(),15.6875);
audio.seek(4);
assert.equal(audio.getPlayheadTime(),4);
ctx.currentTime += .2;
near(audio.getPlayheadTime(),4.1725);
audio.pause();
ctx.currentTime += 1;
near(audio.getPlayheadTime(),4.1725);

// 大音源解析后，时间戳仍在逐帧更新，却比音频渲染位置落后约 680 毫秒。
const stale = new MidiAudioEngine();
stale.ctx = {state:"running", currentTime:50.05, baseLatency:.01, outputLatency:.04,
  getOutputTimestamp:()=>({contextTime:49.37,performanceTime:performance.now()})};
near(stale.outputTime(),50);
// 有设备延迟报告支持的高延迟输出仍要按真实采样时刻跟随。
stale.ctx.currentTime = 51.05;
stale.ctx.outputLatency = .35;
stale.ctx.getOutputTimestamp = () => ({contextTime:50.71,performanceTime:performance.now()});
near(stale.outputTime(),50.71);

// 在 Node 中加载与 Qt 相同的处理器，模拟暂停前已经入队的未来音符。
globalThis.currentTime = 1;
globalThis.sampleRate = 48000;
globalThis.AudioWorkletProcessor = class { port = {postMessage(){}}; };
let processor;
globalThis.registerProcessor = (_, C) => { processor = new C({processorOptions:{processorConfig:{}}}); };
await import("../ui/midi_editor_web/vendor/spessasynth_processor.min.js");
const core = processor.core;
const synth = core.synthesizer;
synth.processMessage([144,60,100],0,{time:1.11});
synth.processMessage([128,60,0],0,{time:2.4});
assert.equal(synth.eventQueue.length,2);
core.handleMessage({type:"stopAll",channelNumber:-1,data:1});
assert.equal(synth.eventQueue.length,0);

const held = new MidiAudioEngine();
held.ctx = {currentTime:2};
held.isPlaying = true;
const events = [];
held._triggerFallbackVoice = (pitch, v, drum, when, length) => events.push({pitch,when,length});
held.bindCallbacks({getDocument:()=>({tracks:[
  {notes:[{start:3,end:5,pitch:52,velocity:88},{start:4,end:4.2,pitch:65,velocity:76}]},
  {is_drum:true,notes:[{start:3.9,end:4.3,pitch:40,velocity:83}]}
]})});
held.seek(4);
held._schedulerTick();
assert.deepEqual(events.map(e=>e.pitch),[52,65]);
near(events[0].length,1);
near(events[0].when,2.012);

// 渲染已回到循环开头时，设备仍在播放上一轮的末尾。
const loop = new MidiAudioEngine();
loop.ctx = {currentTime:5, baseLatency:.01, outputLatency:.04, state:"running"};
loop.bindCallbacks({getDocument:()=>({duration:10,tracks:[]})});
loop.isPlaying = true;
loop._anchorCtxTime = 4;
loop._anchorSongTime = 1;
loop.setLoop(true,1,2);
loop._schedulerTick();
near(loop.getPlayheadTime(),1.95);
loop.ctx.currentTime = 5.055;
// 画面预判下一轮时，不得把暂停和定位也带到下一轮。
near(loop.getPlayheadTime(1000),1.029);
near(loop.getPlayheadTime(),2);
loop.ctx.currentTime = 5.08;
near(loop.getPlayheadTime(),1.018);
loop.ctx.currentTime = 6.02;
loop._schedulerTick();
loop.seek(1.5);
near(loop.getPlayheadTime(),1.5);

// 屏幕每 16 毫秒刷新，回调到达时间在帧内来回浮动，设备始终落后渲染 46 毫秒。
const display = new MidiAudioEngine();
display.isPlaying = true;
display._anchorCtxTime = 0;
display._anchorSongTime = 0;
const hostClock = globalThis.performance;
let now = 1000;
Object.defineProperty(globalThis,"performance",{configurable:true,value:{now:()=>now}});
try {
  display.ctx = {
    state:"running", get currentTime(){return now/1000;},
    getOutputTimestamp:()=>({contextTime:(now-50)/1000,performanceTime:now-4})
  };
  let last;
  for(let i=0;i<150;i++) {
    const frame = 1000+i*16;
    now = frame + (i%2 ? 15 : 1);
    const shown = display.getPlayheadTime(frame);
    if(i) near(shown-last,.016);
    // 16 毫秒一帧时，按约 35 毫秒的窗口呈现时间校准。
    if(i>60) near(shown,(frame+8-46+35)/1000);
    last = shown;
  }
  // 掉帧后直接对齐，160 Hz 下精细移动。中途定位不沿用上一段的谱面位置。
  now = 4000;
  near(display.getPlayheadTime(now),3.989);
  near(display.getPlayheadTime(),3.954);
  display.bindCallbacks({getDocument:()=>({duration:180,tracks:[]})});
  display.seek(80);
  near(display.getPlayheadTime(now),80);
  for(let i=1;i<=1600;i++) {
    const frame = 4000+i*6.25;
    now = frame + (i%2 ? 5 : 0);
    const shown = display.getPlayheadTime(frame);
    if(i>12) near(shown-last,.00625);
    last = shown;
  }
  // 160 Hz 下画面提前量缩短到约 14 毫秒。
  near(last,89.95825);

  // 个别输出时间戳暂时跑到渲染头，随后设备回报恢复。画面不应先冲再停。
  const steady = display.ctx.getOutputTimestamp;
  for (let i = 1; i <= 48; i++) {
    now += 6.25;
    display.ctx.getOutputTimestamp = i % 16 === 1
      ? () => ({contextTime:now/1000, performanceTime:now}) : steady;
    const shown = display.getPlayheadTime(now);
    near(shown-last,.00625);
    last = shown;
  }
  near(last,90.25575);

  // 设备持续增加 60 毫秒延迟时，画面只能减速校准，不能后退或长期失去同步。
  display.ctx.getOutputTimestamp = () => ({contextTime:(now-110)/1000, performanceTime:now-4});
  for (let i = 0; i < 240; i++) {
    now += 6.25;
    const shown = display.getPlayheadTime(now);
    assert.ok(shown > last && shown-last <= .00751);
    last = shown;
  }
  near(last,91.69575);

  // KA13 回报的输出采样点偶尔比查询时刻晚几毫秒，需要向前换算到当前时刻。
  now += 500;
  display.ctx.getOutputTimestamp = () => ({contextTime:(now-38)/1000, performanceTime:now+8});
  near(display.getPlayheadTime(now),92.25575);
  near(display.getPlayheadTime(),92.242);
  display.setPlaybackRate(.5);
  now += 500;
  near(display.getPlayheadTime(now) - display.getPlayheadTime(),.006875);
  const audible = display.getPlayheadTime();
  display.pause();
  near(display.getPlayheadTime(now),audible);
} finally {
  Object.defineProperty(globalThis,"performance",{configurable:true,value:hostClock});
}
