/**
 * ScoreStem Studio · 跨平台双时钟音频同步引擎
 *
 * 特性：
 * 1. 基于 SpessaSynth (WorkletSynthesizer, Apache-2.0) 在独立 AudioWorklet 线程渲染 SF3/SF2/DLS 音色。
 * 2. 尚未下载 SoundFont 时自动降级至内置温润 WebAudio 钢琴/鼓组合成器，保证随时可听。
 * 3. 与参考原声音频共享同一个 AudioContext 硬件时钟，支持 A/B 混音滑块、0.5x~1.25x 倍速与 A-B 循环。
 */

import { WorkletSynthesizer } from "./vendor/spessasynth_bundle.js";

export class MidiAudioEngine {
  constructor() {
    this.ctx = null;
    this.synth = null;
    this.synthReady = false;
    this.sfLoaded = false;
    this.activeSoundFontId = "";
    this.activeSoundFontLabel = "内置基础音色";
    this._workletLoaded = false;
    this._initPromise = null;

    // 主混音节点
    this.midiGain = null;
    this.audioGain = null;
    this.metroGain = null;
    this.midiVolume = 1.0;
    this.audioVolume = 0.75;
    this.abMode = "mix"; // "midi" | "mix" | "audio"
    this.metronomeEnabled = false;

    // 参考原声音频缓冲与轻量化波形包络
    this.refAudioBuffer = null;
    this.refWaveformPeaks = null; // Float32Array [numBuckets], 每个元素为 [0..1] 峰值
    this.refWaveformDuration = 0;
    this.refSourceNode = null;

    // 播放状态与前瞻调度器
    this.isPlaying = false;
    this.playbackRate = 1.0;
    this.playheadTime = 0.0;
    this._anchorCtxTime = 0.0;
    this._anchorSongTime = 0.0;
    this._lastScheduledSongTime = 0.0;
    this._schedulerTimer = null;
    this._activeNotes = new Map(); // key "ch:pitch" -> { ch, pitch, offSongTime, fallbackVoice }
    this._channelPrograms = new Map();
    this._loopEnabled = false;
    this._loopStart = 0.0;
    this._loopEnd = 0.0;
    this._nextMetroBeatIdx = -1;

    // 文档获取回调，确保播放中实时编辑也能立即生效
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
          await this.synth.isReady;
          this.synth.connect(this.midiGain);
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
    if (!sfMeta || !sfMeta.url) {
      this.sfLoaded = false;
      this.activeSoundFontId = "";
      this.activeSoundFontLabel = "内置基础音色";
      this._onStatusChange("fallback", this.activeSoundFontLabel);
      return false;
    }

    this._onStatusChange("loading", `加载 ${sfMeta.label || sfMeta.filename}…`);
    const ok = await this.ensureSynth();
    if (!ok || !this.synth) {
      this.sfLoaded = false;
      this._onStatusChange("fallback", "AudioWorklet 不可用（已启用基础合成）");
      return false;
    }

    try {
      const resp = await fetch(sfMeta.url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const arrayBuf = await resp.arrayBuffer();
      this.synth.stopAll(true);
      await this.synth.soundBankManager.addSoundBank(arrayBuf, "main");
      this.sfLoaded = true;
      this.activeSoundFontId = sfMeta.id || sfMeta.filename;
      this.activeSoundFontLabel = sfMeta.label || sfMeta.filename;
      this._channelPrograms.clear();
      this._onStatusChange("ready", this.activeSoundFontLabel);
      return true;
    } catch (err) {
      console.error("[AudioEngine] 加载 SoundFont 失败:", err);
      this.sfLoaded = false;
      this._onStatusChange("fallback", `音源加载失败，已回退基础合成`);
      return false;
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
        this._startReferenceAudioAt(this.getPlayheadTime());
      }
      return true;
    } catch (err) {
      console.warn("[AudioEngine] 参考原声解码失败:", err);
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

  setMixer({ midiVolume, audioVolume, abMode, metronomeEnabled }) {
    if (typeof midiVolume === "number") this.midiVolume = midiVolume;
    if (typeof audioVolume === "number") this.audioVolume = audioVolume;
    if (typeof abMode === "string") this.abMode = abMode;
    if (typeof metronomeEnabled === "boolean") this.metronomeEnabled = metronomeEnabled;
    this._applyMixerGains();
  }

  _applyMixerGains() {
    if (!this.ctx || !this.midiGain || !this.audioGain) return;
    const now = this.ctx.currentTime;
    const midiTarget = this.abMode === "audio" ? 0 : this.midiVolume;
    const audioTarget = this.abMode === "midi" ? 0 : this.audioVolume;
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

  getPlayheadTime() {
    if (!this.isPlaying || !this.ctx) return this.playheadTime;
    return Math.max(0, this._anchorSongTime + (this.ctx.currentTime - this._anchorCtxTime) * this.playbackRate);
  }

  seek(timeSec) {
    const t = Math.max(0, Number(timeSec) || 0);
    this.playheadTime = t;
    if (this.isPlaying) {
      this._reanchorPlayback(t);
    }
  }

  /** 为多轨分配严格符合 GM 的 MIDI 通道（鼓组锁定 Ch.9） */
  _assignTrackChannels(tracks) {
    const free = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15];
    return tracks.map((tr) => {
      if (tr.is_drum) return 9;
      return free.length > 0 ? free.shift() : 15;
    });
  }

  _syncChannelProgram(channel, program, isDrum) {
    if (!this.sfLoaded || !this.synth) return;
    if (isDrum || channel === 9) return;
    const cleanProg = Math.max(0, Math.min(127, Math.round(program || 0)));
    if (this._channelPrograms.get(channel) !== cleanProg) {
      this.synth.programChange(channel, cleanProg);
      this._channelPrograms.set(channel, cleanProg);
    }
  }

  /** 点击琴键、选音符或拖拽移调时的即时短促试听 */
  async auditionNote(pitch, velocity = 96, program = 0, isDrum = false, durationSec = 0.28) {
    const ctx = await this.ensureContext();
    const p = Math.max(0, Math.min(127, Math.round(pitch)));
    const vel = Math.max(1, Math.min(127, Math.round(velocity)));
    const ch = isDrum ? 9 : 14; // 使用独立试听通道，避免冲掉主轨道音色状态

    if (this.sfLoaded && this.synth) {
      this._syncChannelProgram(ch, program, isDrum);
      const now = ctx.currentTime + 0.005;
      this.synth.noteOn(ch, p, vel, { time: now });
      this.synth.noteOff(ch, p, { time: now + Math.max(0.08, durationSec) });
      return;
    }

    this._triggerFallbackVoice(p, vel, isDrum, ctx.currentTime + 0.005, Math.max(0.08, durationSec));
  }

  async play(startFromSec = null) {
    const ctx = await this.ensureContext();
    if (this.ctx.state === "suspended") {
      await this.ctx.resume();
    }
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

  _reanchorPlayback(songTime) {
    this._silenceAll();
    const ctx = this.ctx;
    if (!ctx) return;

    this.playheadTime = Math.max(0, songTime);
    this._anchorSongTime = this.playheadTime;
    this._anchorCtxTime = ctx.currentTime + 0.03; // 30ms 极微前瞻缓冲确保双轨对齐
    this._lastScheduledSongTime = this.playheadTime - 0.0001;
    this._nextMetroBeatIdx = -1;

    // 预同步各轨道音色与初始踏板状态
    const doc = this._getDocument();
    if (doc && Array.isArray(doc.tracks)) {
      const channels = this._assignTrackChannels(doc.tracks);
      doc.tracks.forEach((tr, idx) => {
        const ch = channels[idx];
        this._syncChannelProgram(ch, tr.program, tr.is_drum);
        if (this.sfLoaded && this.synth) {
          // 复位延音踏板并回放 seek 点之前最新一条 CC64 状态
          let lastCc64 = 0;
          if (Array.isArray(tr.control_changes)) {
            for (const cc of tr.control_changes) {
              if (cc.number === 64 && cc.time <= songTime) {
                lastCc64 = cc.value;
              }
            }
          }
          this.synth.controllerChange(ch, 64, lastCc64, { time: this._anchorCtxTime });
        }
      });
    }

    this._startReferenceAudioAt(songTime);
    this._schedulerTick();
  }

  _startReferenceAudioAt(songTime) {
    this._stopReferenceAudioNode();
    if (!this.refAudioBuffer || !this.ctx || !this.audioGain) return;
    if (songTime >= this.refAudioBuffer.duration) return;

    const src = this.ctx.createBufferSource();
    src.buffer = this.refAudioBuffer;
    src.playbackRate.value = this.playbackRate;
    src.connect(this.audioGain);
    try {
      src.start(this._anchorCtxTime, Math.max(0, songTime));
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
    for (const item of this._activeNotes.values()) {
      if (item.fallbackVoice) {
        try {
          item.fallbackVoice.stop();
        } catch (_err) {
          // 忽略
        }
      }
    }
    this._activeNotes.clear();
  }

  _songToCtxTime(songSec) {
    return this._anchorCtxTime + (songSec - this._anchorSongTime) / this.playbackRate;
  }

  _schedulerTick() {
    if (!this.isPlaying || !this.ctx) return;
    const doc = this._getDocument();
    if (!doc) return;

    const curSong = this.getPlayheadTime();
    const totalDur = Math.max(doc.duration || 8.0, this.refWaveformDuration || 0);

    // 处理 A-B 循环
    if (this._loopEnabled && this._loopEnd > this._loopStart + 0.05 && curSong >= this._loopEnd) {
      this._reanchorPlayback(this._loopStart);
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
    const hasSolo = tracks.some((t) => t.solo);
    const channels = this._assignTrackChannels(tracks);

    for (let i = 0; i < tracks.length; i++) {
      const tr = tracks[i];
      if (tr.muted || (hasSolo && !tr.solo)) continue;
      const ch = channels[i];
      this._syncChannelProgram(ch, tr.program, tr.is_drum);

      // 调度 CC（如 CC64 延音踏板）
      if (this.sfLoaded && this.synth && Array.isArray(tr.control_changes)) {
        for (const cc of tr.control_changes) {
          if (cc.time > winStart && cc.time <= winEnd) {
            const tCtx = Math.max(this.ctx.currentTime + 0.002, this._songToCtxTime(cc.time));
            this.synth.controllerChange(ch, cc.number, cc.value, { time: tCtx });
          }
        }
      }

      // 调度音符事件
      const notes = tr.notes || [];
      for (const n of notes) {
        if (n.start > winStart && n.start <= winEnd) {
          const onCtx = Math.max(this.ctx.currentTime + 0.002, this._songToCtxTime(n.start));
          const offSong = this._loopEnabled ? Math.min(n.end, this._loopEnd) : n.end;
          const durReal = Math.max(0.03, (offSong - n.start) / this.playbackRate);
          const offCtx = onCtx + durReal;

          if (this.sfLoaded && this.synth) {
            this.synth.noteOn(ch, n.pitch, n.velocity, { time: onCtx });
            this.synth.noteOff(ch, n.pitch, { time: offCtx });
          } else {
            this._triggerFallbackVoice(n.pitch, n.velocity, tr.is_drum, onCtx, durReal);
          }
        }
      }
    }

    // 淡雅古典木鱼节拍器
    if (this.metronomeEnabled && doc.tempo_grid) {
      const bpm = Math.max(20, Math.min(300, doc.tempo_grid.bpm || 120));
      const bpb = Math.max(1, doc.tempo_grid.beats_per_bar || 4);
      const secPerBeat = 60 / bpm;
      const firstBeat = Math.max(0, Math.ceil(winStart / secPerBeat));
      const lastBeat = Math.floor(winEnd / secPerBeat);
      for (let b = firstBeat; b <= lastBeat; b++) {
        if (b <= this._nextMetroBeatIdx) continue;
        const beatTime = b * secPerBeat;
        if (beatTime > winStart && beatTime <= winEnd) {
          const tCtx = Math.max(this.ctx.currentTime + 0.002, this._songToCtxTime(beatTime));
          this._triggerMetronomeClick(tCtx, b % bpb === 0);
          this._nextMetroBeatIdx = b;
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
    osc.start(whenCtx);
    osc.stop(whenCtx + 0.045);
  }

  /** 无 SoundFont 时的温润 WebAudio 兜底合成器（低通三角波钢琴 / 合成打击乐） */
  _triggerFallbackVoice(pitch, velocity, isDrum, startCtx, durSec) {
    if (!this.ctx || !this.midiGain) return;
    const amp = Math.max(0.03, (velocity / 127) * 0.22);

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
      env.connect(this.midiGain);
      osc.start(startCtx);
      osc.stop(startCtx + 0.16);
      return;
    }

    const freq = 440 * Math.pow(2, (pitch - 69) / 12);
    const osc1 = this.ctx.createOscillator();
    const osc2 = this.ctx.createOscillator();
    const filter = this.ctx.createBiquadFilter();
    const env = this.ctx.createGain();

    osc1.type = "triangle";
    osc2.type = "sine";
    osc1.frequency.setValueAtTime(freq, startCtx);
    osc2.frequency.setValueAtTime(freq * 2, startCtx);

    const osc2Gain = this.ctx.createGain();
    osc2Gain.gain.value = 0.22;

    filter.type = "lowpass";
    filter.frequency.setValueAtTime(Math.min(7200, freq * 6.5), startCtx);
    filter.frequency.exponentialRampToValueAtTime(Math.max(550, freq * 2.1), startCtx + Math.min(durSec, 0.45));

    const stopAt = startCtx + Math.max(0.05, durSec) + 0.09;
    env.gain.setValueAtTime(0.0001, startCtx);
    env.gain.linearRampToValueAtTime(amp, startCtx + 0.007);
    env.gain.exponentialRampToValueAtTime(amp * 0.48, startCtx + Math.min(0.18, durSec + 0.02));
    env.gain.setValueAtTime(amp * 0.48, startCtx + Math.max(0.04, durSec));
    env.gain.exponentialRampToValueAtTime(0.0001, stopAt);

    osc1.connect(filter);
    osc2.connect(osc2Gain);
    osc2Gain.connect(filter);
    filter.connect(env);
    env.connect(this.midiGain);

    osc1.start(startCtx);
    osc2.start(startCtx);
    osc1.stop(stopAt + 0.02);
    osc2.stop(stopAt + 0.02);
  }
}
