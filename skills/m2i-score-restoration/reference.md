# 乐理级 MIDI 音轨精修查表手册 (`m2i-score-restoration/reference.md`)

本手册汇集 MIR 自动转谱误差分类学、管弦配器音域约束、五大曲风防误伤边界及 `m2i patch` 原子配方，供精修闭环 S1–S6 快速查证。

---

## 零、转谱伪影的物理与模型成因速查（先定因、再动刀）

| 成因层级 | 典型表现 | 上游管线现状（Music2Idea） | 精修层正确职责 vs 禁止误操作 |
| :--- | :--- | :--- | :--- |
| **1. 模型正向条件幻觉** | 交响管乐凭空多出萨克斯/英国管，或一条电贝斯硬拆成电贝斯+原声贝斯两轨 | 已在 `core/midi_pipeline.py` 通过「无偏条件 (`cond=None`) + 家族词表硬掩码」从源头消除 | 若处理旧版工程遗留 MIDI，优先用 `merge_tracks` 归并冗余子轨，勿逐音手删 |
| **2. 孤立分轨串音与残余叠影** | `Synth_Misc`（数学减法残余）在高潮期复读弦乐/管乐和声；或弱管乐空档混入邻轨混响 | 已通过混音相对软 AGC 与 `suppress_residual_stem_bleed_notes` 大幅压制 | 仅对 `Synth_Misc` 高潮段使用 `dedup_against_tracks`；**严禁**对 `Wind` / `Strings` 因“邻轨更响”就删掉同度/八度合法齐奏 |
| **3. 5.0 秒上下文切片缝隙** | 持续长音在 `5.0s` 整数倍处断裂，或同子家族两把近音色乐器（双簧管↔英国管）偶发短换轨 | 持续轨已启用无催眠 `prelude_forcing=True` + 5s 边界缝合与同族声部收敛 | 发现局部残余换轨时，先核对是否处于舒适音域重叠区，用 `move_notes` / `legato_stitch` 局部无损修复 |

---

## 一、八大高频转谱缺陷「双证诊断 × 修复配方」总表

| 缺陷类型 | 声学证据（`m2i audit` / `lint`） | 乐理判据（`harmony` / `mc-*`） | 禁止误伤红线 | `m2i patch` 推荐配方 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 边缘轨局部真演奏被全轨静音** | 全曲能量占比低被默认静音，但局部 4–12 小节在分轨 `audit` 中 `chroma_sim >= 0.70` | 该区间音符构成规整三和弦/齐奏乐句，与 `harmony` 级数严丝合缝 | 严禁直接整轨 `unmute_track` 放回全曲串音 | 先 `keep_bars` 只留真演奏小节 → 再 `unmute_track` |
| **2. 开启轨含大段弦乐/混响串音** | 特定小节命中 `bleed_bars` 或 `midi_only_pcs`，且分轨能量极低 | 音高零散不构成清晰乐思，或与当前和声持续半音冲突 | 严禁删掉真正弱奏（`pp`）的前奏或尾奏旋律 | `delete_bars`（整段纯串音）或 `prune_notes(bars, max_velocity, pitch_classes)` |
| **3. 跨轨旋律乱跳（Track Hopping）** | 同子家族两轨在相邻小节交替发声，单轨音符稀碎 | 两段旋律接缝处音程平滑（≤大六度）且完全落在主载轨舒适音域内 | 严禁跨声学家族合并（如铜管并入木管、人声并入弦乐） | 局部用 `move_notes(from_track, to_track, bars)`；碎片副轨用 `merge_tracks` |
| **4. 泛音鬼音（Overtone Ghost）** | `lint` 报 `transcription_artifacts` 或 `audit` 报 `midi_only_pcs` | 恰好位于强低音上方 `+12 / +19 / +24` 半音，弱力度、无独立乐句延续 | 确认该音级不是当前和弦真实三音/七音/九音 | `prune_notes(track, bars, pitches/pitch_classes, max_velocity)` |
| **5. 孤立八度错位（Octave Error）** | `lint` 报 `register_out_of_range` 或局部频段分布失衡 | 音级（Pitch Class）符合和声，但单音突兀跳离上下文 ±12 半音并破坏声部进行 | 确认不是真实八度大跳乐句（如贝斯 Disco 八度跳、钢琴左手八度伴奏） | `transpose_notes(track, bars, pitches, semitones=±12)` |
| **6. 低频二度打架（< C3 Masking）** | `lint` 报 `low_end_masking_clash` 且 `audit` 粗糙度 `>= 0.35` | `mc-texture-layering`：C3(48) 以下小/大二度落入临界频带严重掩蔽；核对和弦真实低音根音 | 现代电子重低音滑音/交响定音鼓滚奏慎动 | 保留真贝斯根音；将副轨误检低音 `prune_notes` 或 `transpose_notes(+12)` |
| **7. 断裂长音 / 个别音符时值过短 / 漏音** | `lint` 报 `clipped_sustained_durations`；或 `dropout_bars` 报 `audio_only_pcs` | `mc-counterpoint` / `m2i diff` 对照同类段落确认该处应连奏或存在旋律主音 | 严禁把真实跳弓（Spiccato）误拉长成糊音 | 断裂同音用 `legato_stitch(max_gap_sec=0.14)`；截断短音按段用 `adjust_durations`；漏音用 `add_notes` |
| **8. `Synth_Misc` 残余轨二次重复叠加** | `lint` 报 `cross_track_bleed_duplicates`（重合率 >= 30%） | `Synth_Misc` 在高潮期承接了分离漏出的管乐/弦乐余韵，被二次转谱为假竖琴/风琴 | 严禁误删前奏/间奏的真实钢片琴、竖琴或电子主音 | 用 `dedup_against_tracks(track, reference_tracks, bars)` 仅在稠密段落精准剥离重复 |

---

## 二、五大曲风防误伤边界与只读技能路由

> 严禁修改 `skills/mc-*` 原文件，仅按需读取对应技能获取权威乐理细则。

| 曲风类型 | 按需加载只读技能 | 精修核心关注点 | 绝对禁止的“过度纠正” |
| :--- | :--- | :--- | :--- |
| **交响 / 影视管弦** | `mc-style-cinematic`, `mc-orchestration`, `mc-counterpoint`, `mc-texture-layering` | 消灭弦乐/木管/铜管跨轨乱跳；整合重复低音（电贝斯误检 vs 低音提琴）；区分独奏 `40` vs 弦乐群 `48`；清理残余电子铺底 | 禁止强行把 Rubato 量化对齐网格；禁止删掉弦乐震音/颤音快速短音；禁止压平高潮全奏（Tutti）动态 |
| **流行 / 华语 / J-pop** | `mc-style-jpop`, `mc-style-chinese-pop`, `mc-harmony`, `mc-arrangement-arch` | 严格剔除 `Wind` 轨中来自副歌弦乐/合成器的串音污染；保留真实副歌弦乐与钢琴分解；校准人声 `52` 与吉他清晰度 | 禁止误删大调里的借用和弦音（`iv` / `bVI` / `bVII`）及王道/丸サ进行副属七音（`III7` / `I7`） |
| **电子流行 / EDM** | `mc-style-edm`, `mc-sound-design`, `mc-mix-intent` | 抢救前奏/Drop 中的真实短铜管齐奏（`keep_bars` + `unmute_track`）；核查被误标为竖琴/定音鼓的合成拨弦与 Sub 撞击；清理高频混响碎音 | 禁止把电子恒定力度（`flat_velocity_ai_tell`）强行改成古典揉弦起伏；禁止删除 Sidechain 呼吸空隙 |
| **City Pop / R&B / 爵士** | `mc-style-citypop-rnb`, `mc-style-jazz`, `mc-rhythm-section` | 守住电钢/吉他密集七九十一和弦 Voicing；核对贝斯抢拍律动与底鼓咬合；清理人声气声误检的杂散碎音 | 绝对禁止把 `maj7 / m9 / 13 / #9 / b13 / alt` 色彩张力音当成“和声错音”删除！ |
| **摇滚 / 乐队编制** | `mc-style-rock-band`, `mc-rhythm-groove`, `mc-rhythm-section` | 清理失真吉他泛音激发出的伪管乐/伪弦乐串音；解决双吉他 + 贝斯在 `E2–E3` 的低频混浊 | 禁止把失真吉他的纯五度强力和弦（Power Chord）和推弦半音微调当错音修掉 |

---

## 三、常见乐器物理舒适音域（Tessitura）与 GM 校准参考

| 声部家族 | 乐器名 | GM 号 | 物理极限音域 | 常规舒适音域 | 常见转谱错配提醒 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **弓弦** | 小提琴 / 弦乐群 | `40` / `48` | `G3(55)–E7(100)` | `G3(55)–C7(96)` | 交响大编制 3+ 复音群奏优先 `48 String Ensemble 1` |
| **弓弦** | 中提琴 | `41` | `C3(48)–E6(88)` | `C3(48)–G5(79)` | 常与小提琴低音区/大提琴高音区跨轨乱跳 |
| **弓弦** | 大提琴 | `42` | `C2(36)–A5(81)` | `C2(36)–A4(69)` | C2 以下绝非大提琴（应归低音提琴 `43`） |
| **弓弦** | 低音提琴 | `43` | `E1(28)–G4(67)` | `E1(28)–E3(52)` | 交响曲中常被 `Bass` 模型同时检出电贝斯 `33` 叠影 |
| **木管** | 长笛 / 短笛 | `73` / `72` | `C4(60)–D7(98)` | `C4(60)–A6(93)` | 非纯超高音段（中位 `<86`）严禁误用刺耳短笛 `72` |
| **木管** | 双簧管 / 英国管 | `68` / `69` | `Bb3(58)–G6(91)` | `D4(62)–D6(86)` | 两者音色极近，5s 切片极易互跳，优先整合回主载轨 |
| **木管** | 单簧管 / 大管 | `71` / `70` | `D3(50)–G6(91)` / `Bb1(34)–Eb5(75)` | `E3(52)–C6(84)` / `C2(36)–G4(67)` | 大管低音区常与大提琴重叠 |
| **铜管** | 圆号 | `60` | `B1(35)–F5(77)` | `F2(41)–C5(72)` | 流行歌中弦乐中频极易串音误检为圆号 `60`！ |
| **铜管** | 小号 / 长号 / 大号 | `56` / `57` / `58` | `E3–C6` / `E2–Bb4` / `D1–F4` | `G3–A5` / `F2–G4` / `F1–D4` | SF3 固有响度极大，合奏中力度忌长期超 `105` |
| **弹拨/键盘** | 钢琴 / 竖琴 | `0` / `46` | `A0(21)–C8(108)` / `Cb1(23)–G#7(104)` | 全音域 | 非交响电子曲中的 `46 Harp` 需核查是否为高频合成器拨弦或混响串音 |

---

## 四、`m2i patch` 原子操作 JSON 速查模板

```json
{
  "reason": "简述本轮精修的乐理与声学目标",
  "operations": [
    { "op": "keep_bars", "track": "trumpet", "bars": "5-12" },
    { "op": "unmute_track", "track": "trumpet" },
    { "op": "delete_bars", "track": "french horn", "bars": "1-4,25-64" },
    { "op": "prune_notes", "track": "violin", "bars": "17-18", "pitch_classes": ["C#"], "max_velocity": 48 },
    { "op": "prune_notes", "track": "Piano", "only_artifacts": true },
    { "op": "move_notes", "from_track": "english horn", "to_track": "oboe", "bars": "21-28", "avoid_overlap": true },
    { "op": "merge_tracks", "from_track": "electric bass", "to_track": "contrabass", "dedup_tol_sec": 0.06 },
    { "op": "transpose_notes", "track": "cello", "bars": "33", "pitches": [30], "semitones": 12 },
    { "op": "legato_stitch", "track": "cello", "bars": "1-32", "max_gap_sec": 0.14 },
    { "op": "dedup_against_tracks", "track": "orchestral harp", "reference_tracks": ["violin", "flutes", "french horn"], "bars": "40-120", "onset_tol_sec": 0.12 },
    { "op": "adjust_durations", "track": "violin", "bars": "17-24", "min_duration_sec": 0.14, "legato_fill_gap_sec": 0.08 },
    { "op": "set_program", "track": "violin", "program": 48 },
    { "op": "scale_velocity", "track": "trombone", "bars": "45-52", "factor": 0.88, "max_vel": 110 },
    { "op": "add_notes", "track": "violin", "notes": [{ "pitch": 76, "bar": 24, "beat": 1.0, "duration_beats": 2.0, "velocity": 86 }] },
    { "op": "mute_track", "track": "organ", "reason": "残余铺底串音" }
  ]
}
```
