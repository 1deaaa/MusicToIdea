import { mixAt, mixedValue } from "./mix_state.js";
import { restoreExpression, scheduleExpression } from "./automation.js";
import { timeline } from "./meter.js";
/**
 * Music2Idea · 跨平台双时钟 MIDI 与原声对照音频引擎
 *
 * 特性：
 * 1. 基于 SpessaSynth (WorkletSynthesizer, Apache-2.0) 在独立 AudioWorklet 线程渲染 SF3/SF2/DLS 音色。
 * 2. 尚未下载 SoundFont 时自动降级至内置分家族 WebAudio 合成器，保证随时可听。
 * 3. 与原声参考音频共享同一个 AudioContext 硬件时钟，默认「仅听 MIDI」，可一键切换「MIDI + 原声」或「仅听原声」边听边修。
 */

import { WorkletSynthesizer } from "./vendor/spessasynth_bundle.js";

export class MidiAudioEngine {
  constructor() {
    this.ctx = null;
    this.synth = null;
    this.synthReady = false;
    this.sfLoaded = false;
    this.sfLoading = false;
    this.activeSoundFontId = "";
    this.activeSoundFontLabel = "内置基础音色";
    this._workletLoaded = false;
    this._initPromise = null;

    // 混音节点（默认仅听 MIDI）
    this.midiGain = null;
    this.audioGain = null;
    this.metroGain = null;
    this.midiVolume = 1.0;
    this.audioVolume = 0.75;
    this.listenMode = "midi"; // "midi" | "both" | "audio"
    this.metronomeEnabled = false;

    // 原声参考缓冲与轻量化波形包络
    this.refAudioBuffer = null;
    this.refWaveformPeaks = null;
    this.refWaveformDuration = 0;
    this.refSourceNode = null;

    // 播放状态与前瞻调度器
    this.isPlaying = false;
    this.playbackRate = 1.0;
    this.playheadTime = 0.0;
    this._anchorCtxTime = 0.0;
    this._anchorSongTime = 0.0;
    this._lastOutputTime = 0;
    this._displayClock = null;
    this._framePeriod = 1 / 60;
    this._loopTails = [];
    this._lastScheduledSongTime = 0.0;
    this._schedulerTimer = null;
    this._pendingClicks = new Set();
    this._channelPrograms = new Map();
    this._channelMuted = new Map();
    this._allocatedChannels = 16;
    this._fallbackVoicesByTrack = new Map();
    this._loopEnabled = false;
    this._loopStart = 0.0;
    this._loopEnd = 0.0;
    this._nextMetroBeatIdx = -1;

    this._getDocument = () => null;
    this._onPlaybackStop = () => {};
    this._onStatusChange = () => {};
  }

  bindCallbacks({ getDocument, onPlaybackStop, onStatusChange }) {
    if (getDocument) this._getDocument = getDocument;
    if (onPlaybackStop) this._onPlaybackStop = onPlaybackStop;
    if (onStatusChange) this._onStatusChange = onStatusChange;
  }

  async ensureContext() {
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AudioCtx({ latencyHint: "interactive" });
      this.midiGain = this.ctx.createGain();
      this.audioGain = this.ctx.createGain();
      this.metroGain = this.ctx.createGain();
      this.metroGain.gain.value = 0.28;

      this.midiGain.connect(this.ctx.destination);
      this.audioGain.connect(this.ctx.destination);
      this.metroGain.connect(this.ctx.destination);
      this._applyMixerGains();
    }
    if (this.ctx.state === "suspended") {
      try {
        await this.ctx.resume();
      } catch (_err) {
        // 首次用户交互前可能受自动播放策略限制，交互时会自动恢复
      }
    }
    return this.ctx;
  }

  async ensureSynth() {
    if (this.synthReady && this.synth) return true;
    if (this._initPromise) return this._initPromise;

    this._initPromise = (async () => {
      try {
        const ctx = await this.ensureContext();
        if (!this._workletLoaded) {
          await ctx.audioWorklet.addModule("./vendor/spessasynth_processor.min.js");
          this._workletLoaded = true;
        }
        if (!this.synth) {
          this.synth = new WorkletSynthesizer(ctx);
          this.synth.worklet.onprocessorerror = (ev) => {
            console.error("[AudioEngine] AudioWorkletProcessor 异常，已自动回退基础合成:", ev);
            this.sfLoaded = false;
            this.synthReady = false;
            this._onStatusChange("fallback", "Worklet 异常，已自动回退基础合成");
          };
          // 1. 先连接主混音输出 (output 0)
          this.synth.connect(this.midiGain);
          // 2. 将 SpessaSynth 其余辅助/分通道可视化输出 (output 1..17) 接入静音汇流节点，
          //    防止 Chromium 122 (QtWebEngine 6.8) 对未连接输出传入空数组引发 AudioWorklet::process() 崩溃静音
          this._silentSink = ctx.createGain();
          this._silentSink.gain.value = 0;
          for (let i = 1; i < this.synth.worklet.numberOfOutputs; i++) {
            this.synth.worklet.connect(this._silentSink, i);
          }
          this._silentSink.connect(ctx.destination);

          await this.synth.isReady;
          // 适度提升默认总增益，让单音与多轨试听饱满清晰又不削波
          if (typeof this.synth.setSystemParameter === "function") {
            this.synth.setSystemParameter("gain", 1.25);
          }
        }
        this.synthReady = true;
        return true;
      } catch (err) {
        console.warn("[AudioEngine] SpessaSynth AudioWorklet 初始化失败，启用内置合成兜底:", err);
        this.synthReady = false;
        return false;
      } finally {
        this._initPromise = null;
      }
    })();

    return this._initPromise;
  }

  async loadSoundFont(sfMeta) {
    if (this.sfLoading) return false;
    if (!sfMeta || !sfMeta.url) {
      this.sfLoaded = false;
      this.activeSoundFontId = "";
      this.activeSoundFontLabel = "内置基础音色";
      this._onStatusChange("fallback", this.activeSoundFontLabel);
      return false;
    }

    this.pause();
    this.sfLoading = true;
    this._onStatusChange("loading", `加载 ${sfMeta.label || sfMeta.filename}…`);
    let fallback = "音源加载失败，已回退基础合成";
    try {
      if (!await this.ensureSynth() || !this.synth) {
        fallback = "AudioWorklet 不可用（已启用基础合成）";
        this.sfLoaded = false;
        return false;
      }
      const resp = await fetch(sfMeta.url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const arrayBuf = await resp.arrayBuffer();
      this.synth.stopAll(true);
      await this._installSoundBank(arrayBuf);
      this.sfLoaded = true;
      this.activeSoundFontId = sfMeta.id || sfMeta.filename;
      this.activeSoundFontLabel = sfMeta.label || sfMeta.filename;
      this._channelPrograms.clear();
      this._channelMuted.clear();
      return true;
    } catch (err) {
      console.error("[AudioEngine] 加载 SoundFont 失败:", err);
      this.sfLoaded = false;
      return false;
    } finally {
      this.sfLoading = false;
      if (!this.sfLoaded) {
        this.activeSoundFontId = "";
        this.activeSoundFontLabel = "内置基础音色";
      }
      this._onStatusChange(this.sfLoaded ? "ready" : "fallback", this.sfLoaded ? this.activeSoundFontLabel : fallback);
    }
  }

  async _installSoundBank(buffer) {
    // 大音源在 Worklet 线程解析，实时渲染期间阻塞会让 Qt 的输出时间戳持续错位。
    const ctx = this.ctx;
    const running = ctx.state === "running";
    if (running) await ctx.suspend();
    try {
      await this.synth.soundBankManager.addSoundBank(buffer, "main");
    } finally {
      this._displayClock = null;
      this._lastOutputTime = 0;
      if (running && ctx.state === "suspended") await ctx.resume();
    }
  }

  async loadReferenceAudio(audioUrl) {
    this._stopReferenceAudioNode();
    this.refAudioBuffer = null;
    this.refWaveformPeaks = null;
    this.refWaveformDuration = 0;

    if (!audioUrl) return false;
    try {
      const ctx = await this.ensureContext();
      const resp = await fetch(audioUrl);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const rawBuf = await resp.arrayBuffer();
      const decoded = await ctx.decodeAudioData(rawBuf);
      this.refAudioBuffer = decoded;
      this.refWaveformDuration = decoded.duration;
      this.refWaveformPeaks = this._extractWaveformPeaks(decoded, 4000);
      if (this.isPlaying) {
        // 异步解码完成后，在同一条渲染时间线上接入，不能从已送达设备的位置重播。
        const when = Math.max(this._anchorCtxTime, ctx.currentTime + .012);
        this._startReferenceAudioAt(this._songAt(when), when);
      }
      return true;
    } catch (err) {
      console.warn("[AudioEngine] 原声参考解码失败:", err);
      return false;
    }
  }

  _extractWaveformPeaks(audioBuffer, maxBuckets) {
    const ch0 = audioBuffer.getChannelData(0);
    const ch1 = audioBuffer.numberOfChannels > 1 ? audioBuffer.getChannelData(1) : null;
    const total = ch0.length;
    const buckets = Math.min(maxBuckets, Math.max(200, Math.floor(audioBuffer.duration * 60)));
    const peaks = new Float32Array(buckets);
    const step = total / buckets;
    let globalMax = 1e-4;

    for (let i = 0; i < buckets; i++) {
      const s = Math.floor(i * step);
      const e = Math.min(total, Math.floor((i + 1) * step));
      const stride = Math.max(1, Math.floor((e - s) / 32));
      let peak = 0;
      for (let j = s; j < e; j += stride) {
        const v = ch1 ? 0.5 * (Math.abs(ch0[j]) + Math.abs(ch1[j])) : Math.abs(ch0[j]);
        if (v > peak) peak = v;
      }
      peaks[i] = peak;
      if (peak > globalMax) globalMax = peak;
    }

    const inv = 1 / globalMax;
    for (let i = 0; i < buckets; i++) {
      peaks[i] = Math.min(1, peaks[i] * inv);
    }
    return peaks;
  }

  setMixer({ midiVolume, audioVolume, listenMode, metronomeEnabled }) {
    if (typeof midiVolume === "number") this.midiVolume = midiVolume;
    if (typeof audioVolume === "number") this.audioVolume = audioVolume;
    if (typeof listenMode === "string") this.listenMode = listenMode;
    if (typeof metronomeEnabled === "boolean") this.metronomeEnabled = metronomeEnabled;
    this._applyMixerGains();
  }

  _applyMixerGains() {
    if (!this.ctx || !this.midiGain || !this.audioGain) return;
    const now = this.ctx.currentTime;
    const midiTarget = this.listenMode === "audio" ? 0 : this.midiVolume;
    const audioTarget = this.listenMode === "midi" ? 0 : this.audioVolume;
    this.midiGain.gain.setTargetAtTime(midiTarget, now, 0.015);
    this.audioGain.gain.setTargetAtTime(audioTarget, now, 0.015);
  }

  setPlaybackRate(rate) {
    const clean = Math.max(0.25, Math.min(2.0, Number(rate) || 1.0));
    if (Math.abs(clean - this.playbackRate) < 1e-4) return;
    if (this.isPlaying) {
      const cur = this.getPlayheadTime();
      this.playbackRate = clean;
      this._reanchorPlayback(cur);
    } else {
      this.playbackRate = clean;
    }
  }

  setLoop(enabled, startSec, endSec) {
    this._loopEnabled = Boolean(enabled) && endSec > startSec + 0.05;
    this._loopStart = Math.max(0, startSec || 0);
    this._loopEnd = Math.max(this._loopStart, endSec || 0);
  }

  _songAt(contextTime) {
    return this._anchorSongTime + Math.max(0, contextTime - this._anchorCtxTime) * this.playbackRate;
  }

  // 仅供显示、暂停定位使用。声卡输出与提前生成音频的 currentTime 属于两个位置。
  _readOutputTime() {
    const ctx = this.ctx;
    const render = ctx.currentTime;
    const stamp = ctx.getOutputTimestamp?.();
    const age = stamp ? (performance.now() - stamp.performanceTime) / 1000 : NaN;
    const latency = (ctx.baseLatency || 0) + (ctx.outputLatency || 0);
    let time = render - latency;
    // Qt 在部分设备上返回即将输出的采样点。允许短距离反推，避免在两套延迟估计间跳动。
    if (ctx.state === "running" && stamp?.contextTime > 0 && stamp.performanceTime > 0 &&
        age >= -.02 && age < .25 && stamp.contextTime <= render) {
      const sample = stamp.contextTime + age;
      // 时间戳可能持续更新但基准已错位。允许一个缓冲周期的抖动，避免错误基准长期生效。
      const tolerance = Math.max(.015, ctx.baseLatency || 0, latency * .25);
      if (!ctx.outputLatency || Math.abs(time - sample) <= tolerance) time = sample;
    }
    return Math.min(render, Math.max(0, time));
  }

  outputTime() {
    // 暂停、定位和循环边界按设备实际位置处理。
    const time = this._readOutputTime();
    this._lastOutputTime = Math.min(this.ctx.currentTime, Math.max(this._lastOutputTime, time));
    return this._lastOutputTime;
  }

  // 帧时间等间隔递增，但回调可能在帧内提前或迟到。只平滑两种时钟的偏差，
  // 不对播放位置取移动平均，以免匀速播放也积累可见的滞后。
  displayTime(frameMs) {
    if (!Number.isFinite(frameMs)) return this.outputTime();
    const output = this._readOutputTime();
    const last = this._displayClock;
    const dt = last ? (frameMs - last.frameMs) / 1000 : 0;
    const offset = output - frameMs / 1000;
    let time = output;
    const continuous = last && dt >= 0 && dt < .15 && this.ctx.state === "running";
    if (continuous) {
      // 取三帧时钟偏差的中位数，单次异常采样不参与校准，也不会锁住后续帧。
      const a = last.offset, b = last.previous;
      const median = Math.max(Math.min(a, b), Math.min(offset, Math.max(a, b)));
      const predicted = last.time + dt;
      const error = frameMs / 1000 + median - predicted;
      // 设备延迟持续变化时加快收敛，仍然限制单帧速度，不直接跳到设备位置。
      const limit = dt * (Math.abs(error) > .02 ? .2 : .05);
      const correction = error * (1 - Math.exp(-dt / .18));
      time = Math.min(this.ctx.currentTime, predicted + Math.max(-limit, Math.min(limit, correction)));
    }
    this._displayClock = {frameMs, time, offset, previous:continuous ? last.offset : offset};
    if (this.ctx.state !== "running") return time;
    // Qt 窗口在 60 Hz 下读回的画面滞后约 30–42 毫秒，按约两帧预测。
    // 只预测显示位置，绝不把提前量写回时钟。长帧不参与刷新周期估计。
    if (continuous && dt >= .003 && dt <= .020) {
      this._framePeriod += (dt - this._framePeriod) * .06;
    }
    return time + Math.min(.036, this._framePeriod * 2.2);
  }

  getPlayheadTime(frameMs) {
    if (!this.isPlaying || !this.ctx) return this.playheadTime;
    const now = this.displayTime(frameMs);
    // 视觉预判跨过循环边界时，仍保留设备正在播放的尾段供暂停定位。
    if (!Number.isFinite(frameMs)) this._discardPlayedTails(now);
    const tail = this._loopTails.find(part => now < part.until);
    if (tail) return Math.min(tail.end, tail.song + Math.max(0, now - tail.start) * tail.rate);
    const song = this._songAt(now);
    return this._loopEnabled && Number.isFinite(frameMs) ? Math.min(song, this._loopEnd) : song;
  }

  _discardPlayedTails(now) {
    while (this._loopTails.length && now >= this._loopTails[0].until) this._loopTails.shift();
  }

  seek(timeSec) {
    const t = Math.max(0, Number(timeSec) || 0);
    this.playheadTime = t;
    if (this.isPlaying) {
      this._reanchorPlayback(t);
    }
  }

  /** 确保 SpessaSynth 至少拥有 minCount 个独立 MIDI 通道（突破 16 通道限制，支持大型交响总谱） */
  _ensureSynthChannels(minCount) {
    if (!this.synth || minCount <= this._allocatedChannels) return;
    while (this._allocatedChannels < minCount) {
      if (typeof this.synth.addNewChannel === "function") {
        this.synth.addNewChannel();
      } else {
        break;
      }
      this._allocatedChannels += 1;
    }
  }

  /** 为每条轨道分配唯一独立 MIDI 通道（鼓轨独占 ch % 16 === 9，旋律轨绝不共用通道，杜绝串音与静音串扰） */
  _assignTrackChannels(tracks) {
    let nextMelodic = 0;
    let nextDrum = 9;
    const assigned = [];
    for (const tr of tracks) {
      if (tr && tr.is_drum) {
        assigned.push(nextDrum);
        nextDrum += 16;
      } else {
        while (nextMelodic % 16 === 9) nextMelodic += 1;
        assigned.push(nextMelodic);
        nextMelodic += 1;
      }
    }
    return assigned;
  }

  /** 获取不与当前文档任何轨道冲突的独立试听通道 */
  _getAuditionChannel(isDrum) {
    if (isDrum) return 9;
    const doc = this._getDocument();
    const tracks = doc?.tracks || [];
    const channels = this._assignTrackChannels(tracks);
    const used = new Set(channels);
    let ch = 14;
    while (used.has(ch) || ch % 16 === 9) {
      ch += 1;
    }
    this._ensureSynthChannels(ch + 1);
    return ch;
  }

  /** 精准设置单个独立通道的静音状态（仅切断该通道声音，绝不影响其他轨道或原声） */
  _setChannelMuted(channel, muted, { force = false } = {}) {
    if (!this.sfLoaded || !this.synth) return;
    const ch = Math.max(0, Math.round(channel));
    const flag = Boolean(muted);
    if (!force && this._channelMuted.get(ch) === flag) return;
    this._ensureSynthChannels(ch + 1);
    const chObj = this.synth.midiChannels?.[ch];
    if (chObj && typeof chObj.setSystemParameter === "function") {
      chObj.setSystemParameter("isMuted", flag);
    } else if (typeof this.synth.post === "function") {
      this.synth.post({
        type: "setChannelSystemParameter",
        channelNumber: ch,
        data: { parameter: "isMuted", value: flag },
      });
    }
    if (flag) {
      // 立刻释放该通道内所有已触发或踏板滞留音符，不触碰其他通道
      try {
        this.synth.controllerChange(ch, 64, 0);
        this.synth.controllerChange(ch, 120, 0);
      } catch (_err) {
        // 忽略瞬时异常
      }
    }
    this._channelMuted.set(ch, flag);
  }

  /** 立刻停止指定轨道的兜底 WebAudio 合成声部 */
  _stopFallbackVoicesForTrack(trackIndex) {
    const set = this._fallbackVoicesByTrack.get(trackIndex);
    if (!set || set.size === 0 || !this.ctx) return;
    const now = this.ctx.currentTime;
    for (const v of set) {
      try {
        v.env.gain.cancelScheduledValues(now);
        v.env.gain.setTargetAtTime(0.0001, now, 0.01);
        v.osc1.stop(now + 0.035);
        if (v.osc2) v.osc2.stop(now + 0.035);
      } catch (_err) {
        // 已停止
      }
    }
    set.clear();
  }

  /** 实时同步每条轨道的静音 / 独奏状态到各自独立通道（只静音目标轨，绝不导致整曲静音） */
  syncTrackMuteSolo({ force = false } = {}) {
    const doc = this._getDocument();
    const tracks = doc?.tracks || [];
    if (tracks.length === 0) return;

    const hasSolo = tracks.some((t) => Boolean(t.solo));
    const channels = this._assignTrackChannels(tracks);
    const maxCh = channels.reduce((m, c) => Math.max(m, c), 15);
    this._ensureSynthChannels(maxCh + 1);

    for (let i = 0; i < tracks.length; i++) {
      const tr = tracks[i];
      const effectiveMuted = Boolean(tr.muted) || (hasSolo && !tr.solo);
      const ch = channels[i];
      this._setChannelMuted(ch, effectiveMuted, { force });
      this._syncTrackMix(tr, ch, i);
      if (effectiveMuted) {
        this._stopFallbackVoicesForTrack(i);
      } else {
        this._syncChannelProgram(ch, tr.program, tr.is_drum);
      }
    }
  }

  _getTrackVolumePct(tr) {
    const v = Number(tr?.volume);
    if (!Number.isFinite(v)) return 100;
    return Math.max(0, Math.min(150, Math.round(v)));
  }

  // 回放与预览都按原谱控制器取值，实时推子变化不改音符力度。
  _syncTrackMix(track, channel, index) {
    if (this.sfLoaded && this.synth) {
      const at = this.isPlaying ? this._songAt(this.ctx.currentTime) : this.playheadTime;
      for (const [k,v] of mixAt(track,at)) this.synth.controllerChange(channel,k,v);
      // 覆盖预调度窗口中使用旧推子的控制器事件。
      if (this.isPlaying) {
        for (const c of track.control_changes || []) {
          if (c.time > this._lastScheduledSongTime) break;
          if (c.time > at && (c.number === 7 || c.number === 10))
            this.synth.controllerChange(channel,c.number,mixedValue(track,c.number,c.value),
              {time:this._songToCtxTime(c.time)});
        }
      }
    }
    for (const voice of this._fallbackVoicesByTrack.get(index) || [])
      voice.mix?.update(track,this.ctx.currentTime);
  }

  syncTrackVolume(trackIndex) {
    const tracks = this._getDocument()?.tracks || [];
    if (tracks[trackIndex]) this._syncTrackMix(tracks[trackIndex],this._assignTrackChannels(tracks)[trackIndex],trackIndex);
  }

  // 鼓与旋律共用控制器回放。拖动推子时，重排仍在发声的音符剩余曲线。
  _fallbackVoiceMix(track, start, at, duration, rate) {
    const gain = this.ctx.createGain(), pan = this.ctx.createStereoPanner();
    gain.connect(pan);
    pan.connect(this.midiGain);
    const update = (source, now) => {
      const begin = Math.max(now,start);
      const current = at + (begin-start)*rate;
      gain.gain.cancelScheduledValues(begin);
      pan.pan.cancelScheduledValues(begin);
      let volume = 100, position = 64, level = 127;
      const write = time => {
        const g = mixedValue(source,7,volume)*level/12700;
        const p = (mixedValue(source,10,position)-64)/64;
        if (time === begin && begin > start) {
          gain.gain.setTargetAtTime(g,time,.008);
          pan.pan.setTargetAtTime(p,time,.008);
        } else {
          gain.gain.setValueAtTime(g,time);
          pan.pan.setValueAtTime(p,time);
        }
      };
      for (const c of source.control_changes || []) {
        if (c.time > at + duration*rate) break;
        if (c.time > current) continue;
        if (c.number === 7) volume = c.value;
        if (c.number === 10) position = c.value;
        if (c.number === 11) level = c.value;
      }
      write(begin);
      for (const c of source.control_changes || []) {
        if (c.time > at + duration*rate) break;
        if (c.time <= current) continue;
        if (c.number === 7) volume = c.value;
        else if (c.number === 10) position = c.value;
        else if (c.number === 11) level = c.value;
        else continue;
        write(start+(c.time-at)/rate);
      }
    };
    update(track,start);
    return {input:gain,update};
  }

  _syncChannelProgram(channel, program, isDrum, { force = false } = {}) {
    if (!this.sfLoaded || !this.synth) return;
    const ch = Math.max(0, Math.round(channel));
    this._ensureSynthChannels(ch + 1);
    if (isDrum || ch % 16 === 9) {
      if (force) {
        this.synth.controllerChange(ch, 0, 0);
        this.synth.controllerChange(ch, 32, 0);
        this.synth.programChange(ch, 0);
      }
      return;
    }
    const cleanProg = Math.max(0, Math.min(127, Math.round(program || 0)));
    if (force || this._channelPrograms.get(ch) !== cleanProg) {
      // 显式归零 Bank Select (CC0/CC32)，确保标准 GM Program 精准命中
      this.synth.controllerChange(ch, 0, 0);
      this.synth.controllerChange(ch, 32, 0);
      this.synth.programChange(ch, cleanProg);
      this._channelPrograms.set(ch, cleanProg);
    }
  }

  /** 用户在运行中或暂停时切换轨道乐器/鼓组后，立即生效（无需手动重启播放） */
  applyTrackInstrumentChange() {
    this._channelPrograms.clear();
    const doc = this._getDocument();
    if (!doc || !Array.isArray(doc.tracks)) return;

    if (this.isPlaying) {
      // 播放中切换：立刻无缝重锚当前时刻，让新音色/新通道在下一毫秒立即响起
      const cur = this.getPlayheadTime();
      this._reanchorPlayback(cur);
      return;
    }

    // 暂停时切换：立即向合成器同步所有独立通道最新 Program 与静音状态
    if (this.sfLoaded && this.synth) {
      const channels = this._assignTrackChannels(doc.tracks);
      const maxCh = channels.reduce((m, c) => Math.max(m, c), 15);
      this._ensureSynthChannels(maxCh + 1);
      doc.tracks.forEach((tr, idx) => {
        this._syncChannelProgram(channels[idx], tr.program, tr.is_drum, { force: true });
      });
      this.syncTrackMuteSolo({ force: true });
    }
  }

  /** 点击琴键、选音符或拖拽移调时的即时短促试听 */
  stopAudition() {
    if (!this.isPlaying) this._silenceAll();
  }

  // 每个参与合奏的声部占用独立通道，播放时间来自预览窗共用的音频时钟。
  preparePhraseMix(tracks, from) {
    const channels = this._assignTrackChannels(tracks);
    const levels = tracks.map(t => this._getTrackVolumePct(t));
    const synth = this.sfLoaded && this.synth;
    if (synth) {
      for (const [i, ch] of channels.entries()) {
        const t = tracks[i];
        this._ensureSynthChannels(ch + 1);
        this._setChannelMuted(ch, false);
        this._syncChannelProgram(ch, t.program, t.is_drum, {force:true});
        restoreExpression(synth,ch,t,from,this.ctx.currentTime);
      }
    }
    const trigger = (i, n, when, duration, at) => {
      if (!levels[i] || this.isPlaying) return;
      const t = tracks[i], ch = channels[i];
      if (synth) {
        synth.noteOn(ch, n.pitch, n.velocity, {time:when});
        synth.noteOff(ch, n.pitch, {time:when + duration});
      } else {
        this._triggerFallbackVoice(n.pitch, n.velocity, t.is_drum, when, duration, t.program, i, t, at);
      }
    };
    if (synth) trigger.schedule = (to, when) => {
      for (const [i,t] of tracks.entries()) scheduleExpression(synth,channels[i],t,from,to,when);
      from = to;
    };
    return trigger;
  }

  async auditionNote(pitch, velocity = 96, program = 0, isDrum = false, durationSec = 0.34) {
    const ctx = await this.ensureContext();
    const p = Math.max(0, Math.min(127, Math.round(pitch)));
    const vel = Math.max(1, Math.min(127, Math.round(velocity)));
    const ch = this._getAuditionChannel(isDrum);

    if (this.sfLoaded && this.synth) {
      this._setChannelMuted(ch, false);
      this._syncChannelProgram(ch, program, isDrum, { force: true });
      const now = ctx.currentTime + 0.012;
      this.synth.noteOn(ch, p, vel, { time: now });
      this.synth.noteOff(ch, p, { time: now + Math.max(0.1, durationSec) });
      return;
    }

    this._triggerFallbackVoice(p, vel, isDrum, ctx.currentTime + 0.005, Math.max(0.1, durationSec), program, -1);
  }

  async play(startFromSec = null) {
    if (this.sfLoading) return;
    const ctx = await this.ensureContext();
    if (this.ctx.state === "suspended") {
      await this.ctx.resume();
    }
    if (this.sfLoading) return;
    const startT = startFromSec !== null ? Math.max(0, startFromSec) : this.playheadTime;
    this.isPlaying = true;
    this._reanchorPlayback(startT);

    if (this._schedulerTimer) clearInterval(this._schedulerTimer);
    this._schedulerTimer = setInterval(() => this._schedulerTick(), 22);
  }

  pause() {
    if (!this.isPlaying) return;
    this.playheadTime = this.getPlayheadTime();
    this.isPlaying = false;
    if (this._schedulerTimer) {
      clearInterval(this._schedulerTimer);
      this._schedulerTimer = null;
    }
    this._silenceAll();
  }

  stop() {
    this.pause();
    this.playheadTime = 0;
  }

  _reanchorPlayback(songTime, wrapping = false) {
    this._silenceAll();
    const ctx = this.ctx;
    if (!ctx) return;

    const next = ctx.currentTime + Math.min(.03, Math.max(.012, ctx.baseLatency || 0));
    // 短循环可能有多轮音频排在设备队列里。手动定位依然立即响应。
    if (wrapping) {
      this._discardPlayedTails(this.outputTime());
      this._loopTails.push({start:this._anchorCtxTime, song:this._anchorSongTime,
        end:this._loopEnd, rate:this.playbackRate, until:next});
    } else {
      this._loopTails.length = 0;
    }
    this.playheadTime = Math.max(0, songTime);
    this._anchorSongTime = this.playheadTime;
    // 预留一个设备缓冲周期，限制快速定位时的额外等待。
    this._anchorCtxTime = next;
    this._lastScheduledSongTime = this.playheadTime - 0.0001;
    this._nextMetroBeatIdx = -1;

    // 预同步各轨道独立通道、静音状态、音色与初始踏板状态
    const doc = this._getDocument();
    if (doc && Array.isArray(doc.tracks)) {
      const channels = this._assignTrackChannels(doc.tracks);
      const maxCh = channels.reduce((m, c) => Math.max(m, c), 15);
      this._ensureSynthChannels(maxCh + 1);
      const hasSolo = doc.tracks.some((t) => Boolean(t.solo));

      doc.tracks.forEach((tr, idx) => {
        const ch = channels[idx];
        const effectiveMuted = Boolean(tr.muted) || (hasSolo && !tr.solo);
        this._setChannelMuted(ch, effectiveMuted, { force: true });
        this._syncChannelProgram(ch, tr.program, tr.is_drum, { force: true });
        if (this.sfLoaded && this.synth) {
          restoreExpression(this.synth,ch,tr,songTime,this._anchorCtxTime,effectiveMuted);
        }
      });
    }

    this._startReferenceAudioAt(songTime);
    this._schedulerTick(true);
  }

  _startReferenceAudioAt(songTime, when = this._anchorCtxTime) {
    this._stopReferenceAudioNode();
    if (!this.refAudioBuffer || !this.ctx || !this.audioGain) return;
    if (songTime >= this.refAudioBuffer.duration) return;

    const src = this.ctx.createBufferSource();
    src.buffer = this.refAudioBuffer;
    src.playbackRate.value = this.playbackRate;
    src.connect(this.audioGain);
    try {
      src.start(when, Math.max(0, songTime));
      this.refSourceNode = src;
    } catch (_err) {
      // 忽略越界 start
    }
  }

  _stopReferenceAudioNode() {
    if (this.refSourceNode) {
      try {
        this.refSourceNode.stop();
        this.refSourceNode.disconnect();
      } catch (_err) {
        // 已停止
      }
      this.refSourceNode = null;
    }
  }

  _silenceAll() {
    this._stopReferenceAudioNode();
    if (this.sfLoaded && this.synth) {
      try {
        this.synth.stopAll(true);
      } catch (_err) {
        // 忽略
      }
    }
    for (const click of this._pendingClicks) click.stop();
    for (const trackIdx of this._fallbackVoicesByTrack.keys()) {
      this._stopFallbackVoicesForTrack(trackIdx);
    }
    this._fallbackVoicesByTrack.clear();
    this._pendingClicks.clear();
  }

  /**
   * 高效计算当前时刻每条轨道的实时演奏活跃度 (0.0 ~ 1.0)，用于驱动左侧乐器卡片 FL Studio 风格呼吸闪烁。
   * 对有序音符数组使用二分定位，30 轨大型总谱每帧耗时 < 0.05ms。
   */
  getActiveTrackEnergies(songTime = null) {
    const doc = this._getDocument();
    const tracks = doc?.tracks || [];
    const energies = new Float32Array(tracks.length);
    if (!this.isPlaying || tracks.length === 0) return energies;

    const t = songTime !== null ? songTime : this.getPlayheadTime();
    const hasSolo = tracks.some((tr) => Boolean(tr.solo));

    for (let i = 0; i < tracks.length; i++) {
      const tr = tracks[i];
      if (tr.muted || (hasSolo && !tr.solo)) continue;
      const notes = tr.notes;
      if (!notes || notes.length === 0) continue;

      // 二分寻找最后一个 start <= t 的音符下标
      let lo = 0;
      let hi = notes.length - 1;
      let upper = -1;
      while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        if (notes[mid].start <= t) {
          upper = mid;
          lo = mid + 1;
        } else {
          hi = mid - 1;
        }
      }
      if (upper < 0) continue;

      // 向前扫描最多 12s 窗口内仍在发声或刚起音的音符
      let best = 0;
      const scanFloor = Math.max(0, t - 12.0);
      for (let j = upper; j >= 0; j--) {
        const n = notes[j];
        if (n.start < scanFloor) break;
        if (n.end >= t - 0.04) {
          const velFactor = 0.55 + (Math.max(1, Math.min(127, n.velocity || 80)) / 127) * 0.45;
          const age = Math.max(0, t - n.start);
          // 起音瞬间 0~180ms 呈现明亮脉动峰，随后柔和稳定在持续亮度
          const attackPulse = age < 0.18 ? 1.0 - (age / 0.18) * 0.42 : 0.58;
          const e = velFactor * attackPulse;
          if (e > best) best = e;
          if (best >= 0.98) break;
        }
      }
      energies[i] = best;
    }
    return energies;
  }

  _songToCtxTime(songSec) {
    return this._anchorCtxTime + (songSec - this._anchorSongTime) / this.playbackRate;
  }

  _schedulerTick(firstWindow = false) {
    if (!this.isPlaying || !this.ctx) return;
    const doc = this._getDocument();
    if (!doc) return;

    const curSong = this._songAt(this.ctx.currentTime);
    const totalDur = Math.max(8.0, doc.duration || 8.0, this.refWaveformDuration || 0);

    // 处理 A-B 循环
    if (this._loopEnabled && this._loopEnd > this._loopStart + 0.05 && curSong >= this._loopEnd) {
      this._reanchorPlayback(this._loopStart, true);
      return;
    }

    // 播放到曲末自动停止
    if (!this._loopEnabled && curSong > totalDur + 0.25) {
      this.pause();
      this.playheadTime = 0;
      this._onPlaybackStop();
      return;
    }

    const lookaheadSong = 0.14 * this.playbackRate;
    const winStart = this._lastScheduledSongTime;
    let winEnd = curSong + lookaheadSong;
    if (this._loopEnabled && this._loopEnd > this._loopStart + 0.05) {
      winEnd = Math.min(winEnd, this._loopEnd);
    }

    if (winEnd <= winStart) return;

    const tracks = doc.tracks || [];
    const hasSolo = tracks.some((t) => Boolean(t.solo));
    const channels = this._assignTrackChannels(tracks);
    const maxCh = channels.reduce((m, c) => Math.max(m, c), 15);
    this._ensureSynthChannels(maxCh + 1);

    for (let i = 0; i < tracks.length; i++) {
      const tr = tracks[i];
      const ch = channels[i];
      const effectiveMuted = Boolean(tr.muted) || (hasSolo && !tr.solo);
      this._setChannelMuted(ch, effectiveMuted);
      if (effectiveMuted) continue;
      this._syncChannelProgram(ch, tr.program, tr.is_drum);

      const volPct = this._getTrackVolumePct(tr);
      if (volPct <= 0) continue;

      if (this.sfLoaded && this.synth)
        scheduleExpression(this.synth,ch,tr,winStart,winEnd,t => this._songToCtxTime(t));

      // 调度音符事件
      const notes = tr.notes || [];
      for (const n of notes) {
        // 定位到长音中间时补回余音，鼓点和即将结束的短尾不重击。
        const resume = firstWindow && !tr.is_drum && n.start < this._anchorSongTime &&
          n.end > this._anchorSongTime + .06 * this.playbackRate;
        if (resume || (n.start > winStart && n.start <= winEnd)) {
          const at = Math.max(n.start, this._anchorSongTime);
          const onCtx = Math.max(this.ctx.currentTime + 0.002, this._songToCtxTime(at));
          const offSong = this._loopEnabled ? Math.min(n.end, this._loopEnd) : n.end;
          const remaining = this._songToCtxTime(offSong) - onCtx;
          if (remaining <= 0) continue;
          const durReal = Math.max(0.03, remaining);
          const offCtx = onCtx + durReal;

          if (this.sfLoaded && this.synth) {
            this.synth.noteOn(ch, n.pitch, n.velocity, { time: onCtx });
            this.synth.noteOff(ch, n.pitch, { time: offCtx });
          } else {
            this._triggerFallbackVoice(n.pitch, n.velocity, tr.is_drum, onCtx, durReal, tr.program, i, tr, at, this.playbackRate);
          }
        }
      }
    }

    // 淡雅古典木鱼节拍器
    if (this.metronomeEnabled && doc.tempo_grid) {
      const map = timeline(doc.tempo_grid);
      for (let bar = map.at(winStart).bar; bar <= map.at(winEnd).bar; bar++) {
        const start = map.start(bar), end = map.start(bar+1);
        const {unit} = map.at(map.time(start));
        for (let q = start; q < end - 1e-7; q += unit) {
          const t = map.time(q);
          if (t <= winStart || t > winEnd || q <= this._nextMetroBeatIdx) continue;
          this._triggerMetronomeClick(Math.max(this.ctx.currentTime + 0.002, this._songToCtxTime(t)), q === start);
          this._nextMetroBeatIdx = q;
        }
      }
    }

    this._lastScheduledSongTime = winEnd;
  }

  _triggerMetronomeClick(whenCtx, isAccent) {
    if (!this.ctx || !this.metroGain) return;
    const osc = this.ctx.createOscillator();
    const env = this.ctx.createGain();
    osc.type = "triangle";
    osc.frequency.setValueAtTime(isAccent ? 1280 : 880, whenCtx);
    osc.frequency.exponentialRampToValueAtTime(isAccent ? 640 : 440, whenCtx + 0.025);

    env.gain.setValueAtTime(0.0001, whenCtx);
    env.gain.linearRampToValueAtTime(isAccent ? 0.55 : 0.3, whenCtx + 0.002);
    env.gain.exponentialRampToValueAtTime(0.0001, whenCtx + 0.04);

    osc.connect(env);
    env.connect(this.metroGain);
    this._pendingClicks.add(osc);
    osc.onended = () => this._pendingClicks.delete(osc);
    osc.start(whenCtx);
    osc.stop(whenCtx + 0.045);
  }

  /** 无 SoundFont 时的分家族 WebAudio 兜底合成器（按 GM Program 区分钢琴/吉他/贝斯/弦乐/管乐/风琴） */
  _triggerFallbackVoice(pitch, velocity, isDrum, startCtx, durSec, program = 0, trackIndex = -1, track = null, at = 0, rate = 1) {
    if (!this.ctx || !this.midiGain) return;
    const mix = track ? this._fallbackVoiceMix(track,startCtx,at,durSec,rate) : null;
    const output = mix?.input || this.midiGain;
    const amp = Math.max(0.03, (velocity / 127) * 0.22);

    const registerVoice = (entry, oscRef) => {
      if (trackIndex < 0) return;
      let set = this._fallbackVoicesByTrack.get(trackIndex);
      if (!set) {
        set = new Set();
        this._fallbackVoicesByTrack.set(trackIndex, set);
      }
      entry.mix = mix;
      set.add(entry);
      oscRef.onended = () => set.delete(entry);
    };

    if (isDrum) {
      const osc = this.ctx.createOscillator();
      const env = this.ctx.createGain();
      const isKick = pitch === 35 || pitch === 36;
      const isHat = pitch === 42 || pitch === 44 || pitch === 46 || pitch === 49 || pitch === 51;
      osc.type = isHat ? "square" : "sine";
      const f0 = isKick ? 130 : isHat ? 2400 : 240;
      const f1 = isKick ? 42 : isHat ? 900 : 95;
      osc.frequency.setValueAtTime(f0, startCtx);
      osc.frequency.exponentialRampToValueAtTime(f1, startCtx + 0.07);
      env.gain.setValueAtTime(0.0001, startCtx);
      env.gain.linearRampToValueAtTime(amp * (isHat ? 0.35 : 1.1), startCtx + 0.003);
      env.gain.exponentialRampToValueAtTime(0.0001, startCtx + (isHat ? 0.06 : 0.14));
      osc.connect(env);
      env.connect(output);
      registerVoice({ env, osc1: osc, osc2: null }, osc);
      osc.start(startCtx);
      osc.stop(startCtx + 0.16);
      return;
    }

    const p = Math.max(0, Math.min(127, Math.round(program || 0)));
    const freq = 440 * Math.pow(2, (pitch - 69) / 12);
    const osc1 = this.ctx.createOscillator();
    const osc2 = this.ctx.createOscillator();
    const filter = this.ctx.createBiquadFilter();
    const env = this.ctx.createGain();
    const osc2Gain = this.ctx.createGain();

    // 按 GM 家族区分基础音色轮廓，确保未装 SF3 时切乐器也有清晰听觉差异
    let attack = 0.007;
    let sustainRatio = 0.48;
    let release = 0.09;
    let cutHigh = Math.min(7200, freq * 6.5);
    let cutLow = Math.max(550, freq * 2.1);

    if (p >= 16 && p <= 23) {
      // 风琴：持续明亮、无衰减
      osc1.type = "sawtooth";
      osc2.type = "square";
      osc2Gain.gain.value = 0.25;
      attack = 0.012;
      sustainRatio = 0.85;
      cutHigh = Math.min(4800, freq * 5.0);
      cutLow = cutHigh * 0.85;
    } else if (p >= 24 && p <= 31) {
      // 吉他：快速拨弦衰减
      osc1.type = p >= 29 ? "sawtooth" : "triangle";
      osc2.type = "sawtooth";
      osc2Gain.gain.value = p >= 29 ? 0.45 : 0.18;
      attack = 0.004;
      sustainRatio = p >= 29 ? 0.6 : 0.22;
      release = 0.07;
      cutHigh = Math.min(8000, freq * 8.0);
      cutLow = Math.max(400, freq * 1.6);
    } else if (p >= 32 && p <= 39) {
      // 贝斯：厚实低通
      osc1.type = "triangle";
      osc2.type = "sine";
      osc2Gain.gain.value = 0.55;
      attack = 0.006;
      sustainRatio = 0.55;
      cutHigh = Math.min(1800, freq * 4.0);
      cutLow = Math.max(180, freq * 1.4);
    } else if ((p >= 40 && p <= 55) || (p >= 88 && p <= 95)) {
      // 弦乐 / 人声合唱 / Pad：柔和慢起音与丰满持续
      osc1.type = "sawtooth";
      osc2.type = "triangle";
      osc2Gain.gain.value = 0.35;
      attack = Math.min(0.09, Math.max(0.025, durSec * 0.22));
      sustainRatio = 0.82;
      release = 0.18;
      cutHigh = Math.min(4200, freq * 4.5);
      cutLow = Math.max(600, freq * 2.8);
    } else if (p >= 56 && p <= 79) {
      // 铜管 / 木管：明亮主谐波
      osc1.type = p <= 63 ? "sawtooth" : "triangle";
      osc2.type = "sine";
      osc2Gain.gain.value = 0.3;
      attack = 0.02;
      sustainRatio = 0.78;
      cutHigh = Math.min(5500, freq * 5.5);
      cutLow = Math.max(700, freq * 3.0);
    } else {
      // 钢琴 / 键琴类默认
      osc1.type = "triangle";
      osc2.type = "sine";
      osc2Gain.gain.value = 0.22;
    }

    // 无音源时也让两个振荡器同步弯音，拖动后从落点处的音高接续。
    for (const [t,v] of track?.pitch_bends || []) {
      if (t > at + durSec * rate) break;
      const when = startCtx + Math.max(0,t-at)/rate;
      for (const osc of [osc1,osc2]) osc.detune.setValueAtTime(v*200/8192,when);
    }
    osc1.frequency.setValueAtTime(freq, startCtx);
    osc2.frequency.setValueAtTime(p >= 32 && p <= 39 ? freq * 0.5 : freq * 2, startCtx);

    filter.type = "lowpass";
    filter.frequency.setValueAtTime(cutHigh, startCtx);
    filter.frequency.exponentialRampToValueAtTime(cutLow, startCtx + Math.min(durSec, 0.45));

    const stopAt = startCtx + Math.max(0.05, durSec) + release;
    env.gain.setValueAtTime(0.0001, startCtx);
    env.gain.linearRampToValueAtTime(amp, startCtx + attack);
    env.gain.exponentialRampToValueAtTime(
      Math.max(0.001, amp * sustainRatio),
      startCtx + Math.min(Math.max(attack + 0.04, 0.18), durSec + 0.02)
    );
    env.gain.setValueAtTime(Math.max(0.001, amp * sustainRatio), startCtx + Math.max(attack + 0.02, durSec));
    env.gain.exponentialRampToValueAtTime(0.0001, stopAt);

    osc1.connect(filter);
    osc2.connect(osc2Gain);
    osc2Gain.connect(filter);
    filter.connect(env);
    env.connect(output);

    registerVoice({ env, osc1, osc2 }, osc1);
    osc1.start(startCtx);
    osc2.start(startCtx);
    osc1.stop(stopAt + 0.02);
    osc2.stop(stopAt + 0.02);
  }
}
