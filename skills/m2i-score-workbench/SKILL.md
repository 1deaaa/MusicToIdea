---
name: m2i-score-workbench
description: 检查全曲被拆散的乐器和反复换轨，按乐句合并、拆分或静音，提交可撤销的整谱 A/B 试听。
---

# 多轨修谱

用户说“是不是同一件乐器”“有哪些问题”时只诊断。用户要试听时发候选，要求直接改时才写入。实时命令在项目根目录执行，离线读取追加 `--file "路径.mid"`。

## 从全曲缩小到短句

1. `./m2i.bat context --json` 核对工程、曲名、轨号、静音和已有整谱候选。不要把默认静音的参考轨算入听感。
2. `./m2i.bat relationships --limit 8 --json`。指定一轨会与其余轨比较，指定 `--track 3,4 --bars 9-24` 只查这两轨。短暂返回 returns、移调四音轮廓 repeated_shapes、同时发声比例 simultaneous_pct、同度比例 unison_pct 都是线索。前后跨轨衔接也可能是正常对答，和弦密集时单音连接统计会漏检。
3. 用 examples 中的 bar、seconds 和 pitches 定位，`inspect --view vertical` 查上下声部，`motifs` 与 `diff` 查重复段，`harmony` 查和声，`support` 对照原曲和疑似来源分轨。参考 m2i-voice-continuity。仅符合和声不能证明属于同一轨。分辨齐奏、音色切换、左右手、复调和长音交接。
4. 控制器与弯音属于整轨。移动或合并音符后会采用目标轨的曲线。源和目标曲线不兼容时，先保留独立声部。鼓轨和旋律轨分开处理。

## 低成本预演

先查 `schema 操作名`。以下示例相互独立，轨号从 0 开始。只采用有证据的改动。

- 整轨归并并保留原轨备查，用 `[{"op":"merge_tracks","from_track":4,"to_track":3,"remove_source":false},{"op":"mute_track","track":4}]`。默认的 remove_source 为 true 会移除空源轨。范围换轨与合并默认只对目标原有的同音高、同起点去重。显式给 dedup_tol_sec 才放宽窗口。avoid_overlap 为 false 时保留重合音，独立齐奏最好分轨，避免同通道同键的松键歧义。
- 片段归并用 `[{"op":"move_notes","from_track":4,"to_track":3,"bars":"9-12"}]`。零散错轨使用同一个紧凑视图的 view 和 keys，独立提交。
- 拆出低声部用 `[{"op":"split_track","track":3,"bars":"9-12","max_pitch":48,"name":"低声部"}]`。新轨追加到末尾，继承原轨控制曲线。仅分离部分音符。
- PowerShell 用单引号包裹数组，管道送入 `./m2i.bat patch --patch - --dry-run --brief --json`。核对影响轨、音数和去重数量。需要谱面提示时加 --lint，需要原声复核时加 --audit 或指定 --audio。--verify-bars 仅限检查范围。

## 交付

将同一份补丁用 `patch --patch 文件 --preview-score --name "副歌归轨" --brief --no-audit --json` 送到编曲台。候选覆盖整谱，同一时间保留一个。用 `context --json` 检查 score_preview 和 A/B 状态。主谱画面、保存与读谱均沿用原稿。提示用户在“仅听 MIDI”下循环问题段，按 A 原谱、B 候选切换，决定采纳或放弃。编辑或切换乐谱会使候选失效。采纳后可用 Ctrl+Z 整批撤销。用户要调整部分内容时基于原谱重新缩小补丁，再发候选。

离线使用 --out 导出新文件，重新 inspect。全谱重建只保留工程支持的 MIDI 数据，第三方自定义事件请保留源文件。
