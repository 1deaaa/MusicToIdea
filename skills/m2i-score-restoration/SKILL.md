---
name: m2i-score-restoration
description: 用户要清理整轨杂音、修正转谱错音、漏音、串音、声部归属或演奏细节时使用。根据局部音符、上下文和录音证据提出可预演、可撤销的最小修改。
---

# 校谱与还原

用户希望学习原曲时，分开报告录音事实、转谱推断和创意建议。用户要改编或翻奏时，先保存还原版，再把创意改动放在独立副本或草稿轨。后台处理命令和归档，面对音乐人用时间、乐句和听感解释。

## “这轨有杂音，帮我看看有哪些给修了”

1. **锁定一轨**。用 `context --json` 核对曲名、轨名、静音状态和起音范围。点名优先，否则“这轨”取实时 active_track_index。离线多轨没有可靠的当前轨，重名或指代冲突才问。空轨先检查是否打开了目标曲。以下 N 换成从 0 起的实际轨号。整轨任务忽略残留框选，用户说“这几颗”时仍限选区。
2. **扫完整轨**。用 `anomalies --track N --json` 和 `inspect --track N --view compact --include-artifacts --json`，分别按 next_offset 追加 `--offset` 读到末页，核对版本与总数。长谱按起音范围分段记录可疑小节，跨段带上前后一小节并按编号去重。再跑 `lint --json` 看全谱碰撞。没有候选也要检查重叠、踏板、弯音和同音叠轨，避免把音源失真或录音底噪当成多余音符。
3. **按发现叠加技能**。主动打开下表对应的 `skills/<名称>/SKILL.md`，可同时命中多行。用实际疑点替换下例小节。

| 线索 | 加载技能与复核方法 |
|---|---|
| 弱短音、泛音、重复起音 | m2i-midi-reading-artifacts + m2i-acoustic-ears-audit。有对齐录音时用 `support --bars 5-8 --track N --audio 原曲.wav --stem 对应分轨.wav`，缺分轨省略 --stem。按段核对，弱证据不等于错音 |
| 突跳、疑似八度错误、重复句差异 | m2i-note-correction + m2i-motif-reconstruction + mc-melody。用 `motifs --track N --json` 找对照句，结合 `harmony --bars 5-8` 和 mc-harmony 保护经过音、倚音 |
| 跨轨重影或声部串入 | m2i-voice-continuity + mc-orchestration + mc-texture-layering。用 `inspect --bars 5-8 --view vertical --include-artifacts` 对照邻轨，保护刻意加倍，整轨清理不改邻轨 |
| 重音突兀、鼓花、拖尾或滑音 | 查 `dynamics --track N` 与 events 视图。力度用 m2i-dynamics-restoration，鼓组叠加 mc-rhythm-groove，踏板和滑音用 m2i-expression-restoration。保留弱拍鬼音和真实颤音 |

4. **只动证据一致的音**。结构、重复句、原声等至少两条独立线索吻合再修。没有录音时降低把握，保留含糊处。用户已要求修就将同一版本中确认的目标合在一次操作，例如 `[{"op":"edit_notes","view":"实际版本","edits":[{"key":"n7","delete":true},{"key":"n21","set":{"velocity":68}}]}]`。编号和数值必须来自本轮，禁止按弱、短阈值整轨扫删。只问原因就只读。
5. **预演与复查**。先 `patch --patch 修谱.json --dry-run --json`，逐条核对 note_delta 的轨号、原值和改动数。版本变化就重读。实时用同一补丁 `--apply-live`，离线加 `--file 原谱.mid --out 校订.mid`。整轨无选区时想先听就导出副本，`--preview` 留给框选音符。读回 context、改动段及其边界，重跑 anomalies 和 lint，有分轨时同范围 `audit --track N --audio 对应分轨.wav --scope matched_stem`。说明扫了哪一轨、修了几处、哪里值得试听、哪些保留，实时可 Ctrl+Z。没有可靠改动就保留原谱。

## 立体声漏音试听

先看 `context` 的复核数量。有留存时用 `review --selection` 或 `review --bars 1-8 --json`，按需加 `--skip-octaves` 排除低八度同时起音的候选，长段用 `--limit` 和 `--offset` 翻页。候选来自立体声和、差通道，默认不参与发声。结合重复乐句、和声和分轨验证，禁止将所有候选直接并入主旋律。用户想试听时可用 `review --bars 1-4 --preview --program 48` 在钢琴窗试听本页，音色为临时假设。分析时不要主动推送。

没有留存且用户想找回漏音、已经有与原声同时间轴的离线 MIDI 时，可以运行 `stereo-review --file 原谱.mid --audio 原曲.flac --bars 1-8 --out 候选.mid`。需要本地 Dettato 有调音符模型，省略小节范围会分析全曲。先确认时轴、录音版本与原谱匹配，单声道不使用本工具。

候选放在副本末尾的 Stereo support 轨。打开和静音这条轨来回试听。钢琴音色用于定位，力度按周边音符估计。尤其核对高八度与尾音，同源声道都检出仍可能是泛音或混响。用户没有明确选定前，保留原谱，不自动写入其他声部。

## 读取与分工

- 原始 MIDI 或实时钢琴窗是演奏数据源。原件保留。模型读取局部语义音符表和声学摘要，通过 JSON 操作提交修改。MusicXML 可辅助核对谱面。避免经过 ABC、量化谱或整首文字重写来回转换微时值、踏板和速度变化。
- 客观数据交给工具，包括音高、起止、节拍、控制器、和声统计、同音重叠及声学差异。模型负责比较重复句、和声与节奏动机、编制习惯、错误解释和改动范围。不能从乐器标签反推声学事实。
- 先用 `context` 确认目标。实时编辑省略 `--file`，根据 `--selection` 或冻结的 `--snapshot` 读选区。离线命令每次显式传同一文件。下例的小节仅示范语法，应替换成实测位置。

```powershell
.\m2i.bat inspect --file "原谱.mid" --bars 9-12 --include-artifacts --json
.\m2i.bat harmony --file "原谱.mid" --bars 9-12 --step 2 --json
.\m2i.bat lint --file "原谱.mid" --bars 9-12 --json
.\m2i.bat audit --file "原谱.mid" --bars 9-12 --audio "原声.wav" --scope full_mix --json
```

先看 2–4 小节及前后衔接。结果截断就缩小区间或限定轨道。速度网格不准时优先用秒。重复句可用 `diff --a 9-12 --b 25-28` 比较，检查移调、替代和弦、尾奏变化与加花。使用 `mc-orchestration`、`mc-counterpoint`、`mc-rhythm-groove` 和对应曲风技能核对。跨版本的成品谱只作评测，不能将答案或曲名写进产品规则。

## 选择干预层次

| 听到的现象 | 先核对 | 建议动作 |
|---|---|---|
| 主旋律或短句消失 | 独立分轨 MIDI、原声、默认静音轨与 Recovered notes | 有清晰独立起音时按短句补回，检查该音是否已在别轨。补音轨钢琴是试听音色 |
| 管乐抢奏或与弦乐撞音 | 用对应分轨和 `audit --track "轨名" --scope matched_stem` 对照，再查呼吸、音色和其他轨的同音 | 有明确归属才移动。保留真实同度、八度叠奏。证据不足时给可静音备选 |
| 旋律突然跳八度或离调 | 比较两侧走向、低频基音、其他重复句和原声 | 保护经过音、倚音、滑音、蓝调音、借用和弦和张力音。仅凭不在调内不改 |
| 合唱被识别为一条跳动的低音 | 对齐人声分轨与混音的多音候选，比较每个音节的同步起音与持续 | 先修主线，再按有依据的声部添加音符，不按和弦自动铺满 |
| 打击乐变成架子鼓或漏滚奏 | 区分鼓通道的键号与旋律通道的定音鼓音高，比较低频瞬态与镲尾 | 分开调整起音和鼓件。保留真实叠击、弱拍、装饰击和摇摆 |
| 延音糊成一片 | 检查实际音长、CC64 有效音长、同键再击与分句 | 只修局部时值。跳弓、吐音、钢琴断奏、电子门控不能统一连奏 |

## 精确改动

局部问题先按工作流总纲读取专项技能。先查 `anomalies`，再用 melody、vertical、velocity 或 events 视图验证。短编号走 `edit_notes` 的 view 版本校验，操作字段以运行时 `schema` 为准。

`inspect --json` 中的 `notes[].key` 是当前音符的校验键，区别于顶层调名。每个音符复制自己的键。一个补丁只放一条 `edit_notes` 操作，内部可批量修改。起止用绝对秒，力度 1–127，音高 0–127。只写有证据的字段。删除只用 `delete: true`，不得与 set 混用。下列键为占位符。

```json
[{"op":"edit_notes","edits":[
  {"key":"复制第一枚音符的键","set":{"pitch":62,"velocity":82}},
  {"key":"复制另一枚音符的键","set":{"end":12.48}}
]}]
```

- 先核对改音后是否同键重叠。过期或重复键会整批拒绝，重新读取后再决定。键不能跨实时与离线文件复用。
- 补音使用单独的 `add_notes`，指定唯一轨道和 `notes` 数组，每个元素含 pitch、start、end、velocity。按段改编可用 `move_notes`、`scale_velocity`、`set_program` 等。先核对批量操作的筛选范围，尤其注意同名轨与 0 基轨号。不要为修一个音执行整段删除。
- 每一轮都从上次确认的版本重新读取。批量操作可能清洗整轨或重建实时文档，优先在副本测试。逐音实时修改检查目标旧值，保留其他轨、选择之外的音符和控制器。

## 预演和验收

```powershell
.\m2i.bat patch --file "原谱.mid" --patch "修订.json" --audio "原声.wav" --verify-bars 9-12 --dry-run --json
.\m2i.bat patch --file "原谱.mid" --patch "修订.json" --out "校订版.mid" --no-audit
```

核对 `note_delta`、影响轨道、事件数和新增警告。按本轮目标比较起音、色度、能量包络、粗糙度，分数冲突时拆成独立改动试听。综合分不能辨认乐器身份或合法不协和。无录音时清楚标出不确定处。用相同音源、相近响度比较原版与校订版，检查变化区间两侧。实时操作用同一会话预演后执行 `--apply-live`，再读回核对，必要时用 Ctrl+Z 撤销。离线 edit_notes 在源文件上定位音符对，仅更改相应的起止事件，保留其他事件的绝对 tick。配对不唯一、时间量化后不足一 tick 或造成同键交叠时会拒绝。其他批量操作会重新编码 MIDI，遇到多端口、弯音和设备专用消息应保留原件，优先用逐音补丁。
