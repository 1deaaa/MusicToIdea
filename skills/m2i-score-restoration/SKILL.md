---
name: m2i-score-restoration
description: 基于权威乐理、管弦配器学与 MIR 声学双证的大模型 MIDI 音轨精修工作流。当自动化 8 轨分离与转谱流程完成后，用户希望动用大模型按严格乐理精修总谱（修复跨轨乱跳、分段抢救真实管乐/铜管齐奏并剥离串音、清除泛音鬼音与八度错位、解决低频掩蔽打架、按曲风校准音色与声场层级）时必须加载。
---

# 大模型乐理级 MIDI 音轨精修工作流 (`m2i-score-restoration`)

本技能接棒在确定性「音频分离 → 专精转谱 → 方案 A 智能轨管」之后，**绝不取代前端物理转谱，而是发挥大模型独有的全局曲式、和声语境、配器声部与曲风推理能力**，用严格可审计的乐理证据将总谱推向真实可听、结构干净的唱片级参考谱。

> **核心原则**：所有只读百科技能（`skills/mc-*`）按需引用，绝不篡改；所有乐谱改动必须经由确定性 `m2i patch` 原子执行，并在提交前后经 `m2i audit`（代理听觉）与 `m2i lint`（工程体检）双重闭环验真。

---

## 一、五条不可违背的精修铁律

1. **声学 + 乐理双证铁律（Dual-Evidence Gate）**
   - 严禁仅凭“乐理觉得这音奇怪”就删音或改音，也严禁仅凭“某个指标偏低”盲目清空小节。
   - 任何删音、移八度或清除串音，必须**同时满足**：
     - **声学证据**：`m2i audit` 标出 `midi_only_pcs` / `bleed_bars` / `dropout_bars` / 低 `chroma_sim`，或 `m2i lint` 标出 `transcription_artifacts` / `register_out_of_range` / `low_end_masking_clash`；
     - **乐理核验**：经 `m2i harmony` 与对应 `mc-*` 技能核实，确认其**不是**合法经过音、倚音、副属和弦、同主小调借用（`iv` / `bVI` / `bVII`）、爵士延伸张力音（`9/#11/13`）或曲风特征音。
2. **曲风边界优先铁律（Genre-First Guardrail）**
   - 动刀前必须先判曲风，并对照 [`reference.md`](reference.md) 第二节加载对应只读曲风技能（`mc-style-cinematic` / `mc-style-jpop` / `mc-style-chinese-pop` / `mc-style-citypop-rnb` / `mc-style-jazz` / `mc-style-rock-band` / `mc-style-edm`）。
   - 严禁用古典四部和声规则误杀爵士变化属和弦、布鲁斯蓝调音、摇滚强力和弦失真或电子铺底。
3. **最小外科手术铁律（Surgical Patch Only）**
   - 严禁让模型整份重写 MIDI；一切改动必须写成 `m2i patch` 原子 JSON 操作（`keep_bars` / `delete_bars` / `prune_notes` / `move_notes` / `merge_tracks` / `transpose_notes` / `legato_stitch` / `set_program` / `scale_velocity` / `add_notes` / `mute_track` / `unmute_track`）。
   - 严格保留未改动音符的微时间（Rubato / Swing）、CC64 踏板、原始节拍网与真实高潮动态（绝不无脑削峰拉平）。
4. **先预演验真、后人耳 A/B 签收铁律（Verify-Then-Audition）**
   - 每套补丁必须先跑 `m2i patch --dry-run` 检查前后 `m2i audit` 综合保真分、色度相似度、粗糙度与 `lint` 警告数；**若保真分显著倒退或引入新警告，立即定位回退**。
   - 永远优先非破坏性导出（`--out *_Restored.mid`）或推送至实时钢琴窗（`--apply-live`，单步 `Ctrl+Z` 可撤销），并用 `m2i focus` 引导用户试听重点小节做最终拍板。
5. **科学证伪与防误杀齐奏铁律（Falsification & Anti-Overpruning Gate）**
   - 动刀前先提出**可证伪假设**（例如：“第 40–56 小节的圆号究竟是弦乐串音，还是真实交响齐奏？”），并预先约定否决标准（若剔除后对应分轨或全曲 `audit` 召回/色度显著倒退，必须撤回该操作）。
   - **严禁按“另一轨更响就删本轨同音”的粗暴规则清理 `Wind` / `Strings`**：交响高潮全奏（Tutti）中木管/铜管与弦乐同度或八度叠奏是标准配器手法，按能量差强删会严重误杀真实管乐；**仅数学减法残余轨（`Synth_Misc` / `Other`）**才适用高潮区间跨轨去重（`dedup_against_tracks`）。
   - **区分上游已解决 vs 局部残余漂移**：前端管线已采用「无偏条件 + 家族掩码解耦解码 + 混音相对软 AGC + `prelude_forcing`」，源头上基本消除 5 秒切轨乱跳与假萨克斯/假双贝斯；若精修时仍见极少数 2–4 小节同子家族短切轨，优先核对时间点是否落在 `5.0s` 整数倍切片缝隙，再按音域与声部平滑度做 `move_notes` / `merge_tracks`。

---

## 二、标准六步乐理精修闭环（S1 → S6）

### S1 · 全局摸底与曲风画像（只读诊断，零盲改）
依次执行以下确定性命令，建立全曲诊断档案：
```bash
.\m2i.bat context --file "<Full_Score.mid>"
.\m2i.bat lint --file "<Full_Score.mid>"
.\m2i.bat audit --file "<Full_Score.mid>" --audio "<原曲音频>"
.\m2i.bat harmony --file "<Full_Score.mid>" --step 4
```
整理出 4 项基础事实：
1. **调性与曲风定性**（交响管弦 / 流行摇滚 / 电子流行 / City Pop-R&B / 爵士等）；
2. **开启轨 vs 方案 A 默认静音轨清单**（特别留意被默认静音的 `Wind` / `Strings` / `Synth_Misc` 是否可能藏有局部真实段落）；
3. **体检异常清单**（`low_end_masking_clash`、`register_out_of_range`、`transcription_artifacts`、`muddy_long_pedal`）；
4. **代理听觉 Worst Bars 清单**（评级 `C/D`、`dropout_bars`、`bleed_bars` 及粗糙度偏高小节）。

---

### S2 · 边缘轨道的「分段抢救」与「局部清串音」
> 确定性管线只能按整轨维度开关静音；**大模型的核心增量之一，就是把“整轨全开或全关”升级为“小节级精准保留与净化”！**

- **场景 A（抢救被整轨静音的真实短段落）**：如流行/电子歌曲中存在 4–8 小节真实铜管齐奏（Brass Stab）或短长笛/萨克斯间奏，因全曲能量占比极低被默认静音。
  1. 用 `m2i inspect --track "<轨名>"` 观察其音符是否集中在特定乐段（例如第 5–12 小节密度高、音高规整成和声齐奏），且在对应分轨音频上跑 `m2i audit --track "<轨名>" --audio "<对应分轨.wav>" --scope matched_stem`；
  2. 若确认某几个小节真实存在且和声匹配，则先用 `keep_bars` 仅保留这几个真实小节（清除其余 90% 的串音小节），再用 `unmute_track` 重新开启！
- **场景 B（净化开启轨中的串音空档与残余重复）**：
  - 若 `m2i lint` 报 `cross_track_bleed_duplicates`（例如交响曲中 `Synth_Misc` 的 `orchestral harp` 在前奏是真实钢片琴/竖琴，但在高潮全奏段落混入了 40%+ 的管弦残余二次重复），**绝不粗暴整轨静音**！改用 `dedup_against_tracks` 仅在高潮/稠密小节区间（如 `bars: "40-120"`）剥离与核心轨重复的音符，完好保住前奏与间奏的真实竖琴/钢片琴；
  - 若某开启轨在静默或弦乐独奏段出现了极弱串音，经 `m2i audit` 确认对应小节属于 `bleed_bars` 或 `midi_only_pcs`，用 `delete_bars` 或带 `max_velocity` / `pitch_classes` 过滤的 `prune_notes` 精准剔除。

---

### S3 · 配器归属、弦乐/管乐时值与音色精修
> 联动只读技能：`skills/mc-orchestration/SKILL.md`（及 `reference.md` 音域/编制表）、`skills/mc-texture-layering/SKILL.md`、`skills/mc-style-cinematic/SKILL.md`。

1. **跨轨旋律乱跳整合**：检查同声学子家族（弓弦 / 木管 / 铜管 / 吉他 / 贝斯）是否存在 2–4 小节的短碎片在两把同族乐器间反复横跳（如双簧管与英国管交替、独奏小提琴与中提琴交替）：
   - 核对主载轨的物理舒适音域（Tessitura，见 [`reference.md`](reference.md) 第三节）与时间空闲状态；
   - 用 `move_notes`（按小节迁移）或 `merge_tracks`（整轨无损吸收且自动去重）合并回真正的主奏乐器。
2. **弦乐/管乐个别音符时值与断裂长音精修**：
   - 当 `m2i lint` 提示 `clipped_sustained_durations` 或人耳/代理听觉发现弦乐连奏段个别音符时值过短被截断时：先对照原声包络确认是真实跳弓（Spiccato）还是转谱截断；
   - 确认属异常截断的乐段，用 `adjust_durations`（如 `min_duration_sec: 0.14` / `legato_fill_gap_sec: 0.08`）按小节精准恢复饱满时值，绝不破坏未选中段落的真实断奏颗粒感；同音高 5 秒切片断裂用 `legato_stitch`（容差 `0.12–0.16s`）缝合。
3. **编制化音色校准**：
   - 交响大编制多复音小提琴群（若仍为 `40 Violin` 且并发和声厚重）→ `set_program: 48`（`String Ensemble 1`）；
   - 交响前奏空灵钢片琴/钟琴被转成 `46 Orchestral Harp` 时，可按实际音色特征评估是否改为 `8 Celesta` 或保留竖琴；
   - 交响乐中若同时出现 `acoustic bass (32)`、`electric bass (33)` 与 `contrabass (43)` 高度重叠 → 清理高频串音后合并去重入 `contrabass (43)`，消除非交响电贝斯拨弦与低中频浑浊；
   - 交响无演唱纯器乐曲中 `Vocals (GAME)` 误检的超音域小提琴（`> C6`）或低音大提琴串音（`< C3`）→ 经分轨 `audit` 核验后精准 `prune_notes` 或整轨静音。

---

### S4 · 和声、泛音鬼音、八度错位与段落一致性精修
> 联动只读技能：`skills/mc-harmony/SKILL.md`、`skills/mc-modulation/SKILL.md`、`skills/mc-counterpoint/SKILL.md`、`skills/m2i-harmony-catalog/SKILL.md`、`skills/m2i-midi-reading-artifacts/SKILL.md`。

逐一处理 S1 标出的异常小节（每次聚焦 4–8 小节，严禁凭空臆断）：
1. **泛音鬼音（Overtone Ghosts）**：若某轨在高八度（`+12`）或十二度（`+19`）出现弱力度短音，且恰好落在 `m2i audit` 的 `midi_only_pcs` 或 `m2i lint` 的 `transcription_artifacts` → 用 `prune_notes`（指定 `bars` + `pitch_classes`/`pitches` + `max_velocity`）精准手术剔除。
2. **八度错位（Octave Errors）**：若旋律线条或贝斯根音突然出现孤立 ±12 半音跳变，既超出该乐器舒适音域（`register_out_of_range`）又违背平滑声部进行（`mc-melody` / `mc-counterpoint`），同时其音级正确 → 用 `transpose_notes`（`semitones: 12` 或 `-12`）精准拉回正确八度！
3. **低频掩蔽碰撞（Low-End Masking < C3）**：当 `m2i lint` 报告 `low_end_masking_clash`（如 C3=48 以下两轨形成小/大二度碰撞）：
   - 先看 `m2i harmony` 确定该小节真正和弦根音/转位低音；
   - 保留真实低音承载轨（贝斯/大提琴/低音提琴/钢琴左手根音），将串音轨中的碰撞错音用 `prune_notes` 清除或将伴奏低音用 `transpose_notes(+12)` 抬离浑浊区。
4. **同结构段落互验与漏音补全**：
   - 运行 `m2i diff --a <A段> --b <A'段>` 对比同类主歌/副歌；若 `m2i audit` 在 A' 段标出明确 `dropout_bars` 或 `audio_only_pcs`，且 A 段同一拍位存在清晰乐思，可用 `add_notes` 参照原曲动态与和声进行小范围补全（力度须符合自然强弱呼吸，禁止全员恒定力度）。

---

### S5 · 声场层级与动态呼吸微调
> 联动只读技能：`skills/mc-mix-intent/SKILL.md`、`skills/mc-arrangement-arch/SKILL.md`。

1. 按「前景主角 / 中景和声与对位 / 后景铺底」盘点所有开启轨的力度中位数与峰值；
2. 仅当某轨在特定段落明显掩蔽主旋律（如持续 Pad / 副铜管压过人声或小提琴）或某主奏段落明显偏虚时，用 `scale_velocity` 做克制微调（建议单次 `factor` 在 `0.82–1.20` 之间，`max_vel` 保留至 `122` 以守住高潮冲击力）。

---

### S6 · 补丁预演、声学验收与人耳协作迭代
1. 将上述全部原子操作汇总为一份带清晰注释逻辑的 `restore_patch.json`，先执行**预演验真**：
   ```bash
   .\m2i.bat patch --file "<Full_Score.mid>" --patch "<restore_patch.json>" --audio "<原曲音频>" --dry-run
   ```
2. **验收门槛**：
   - `lint` 警告数持平或下降（不得引入新的低频打架/音域越界）；
   - `audit` 综合保真分、色度相似度提升或持平，且心理声学粗糙度（Roughness）下降或稳定；
   - 若某项操作导致保真分下滑，必须拆分排查、剔除有害操作后重测！
3. **正式落地与人耳试听**：
   - 导出非破坏性精修总谱：`--out "<歌名>_(Full_Score_Restored).mid"`（若钢琴窗正打开，可附带 `--apply-live` 实现一键写入且 `Ctrl+Z` 整批撤销）；
   - 调用 `m2i focus --bars <最显著改善的小节> --label "AI 精修对比点"`，并向用户简明汇报：
     1. 修了哪 3–5 类核心问题（用人话描述听感变化，附前后保真分/粗糙度对照）；
     2. 明确标出 **最建议优先试听验证的 2–3 处小节位置**；
     3. 询问用户主观听感反馈，进入下一轮微调，直至达到最佳听感！
