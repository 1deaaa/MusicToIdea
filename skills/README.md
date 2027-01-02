# Music2Idea 音乐智能体技能库 (`skills/`)

本目录共内置 **可直接被 Claude Code / OpenAI Codex / Cursor / Antigravity 按需加载的音乐技能**，分为两层互补体系：

1. **核心工作流、代理听觉与读谱教学层（`m2i-*` 原生技能）**：专为 Music2Idea 的「真实音频反编译 → 代理听觉声学质检 → 大模型乐理外科精修 → 确定性 CLI 读谱 → 零基础小白讲谱 → 启发变奏草稿」闭环打造，解决通用乐理库普遍缺失的 **文本模型“无听力”痛点、AI 扒谱鬼音排雷与外科精修、确定性防幻觉、`m2i` 钢琴窗实时联动与去 AI 味教学**。
2. **权威乐理、编曲与风格百科层（23 项 `mc-*` 社区技能，MIT 协议引入）**：精选引入自开源项目 [`jtydhr88/music-composition-skills`](https://github.com/jtydhr88/music-composition-skills)（Copyright © 2026 Terry Jia，完整保留原仓库 [`LICENSE`](THIRD_PARTY_LICENSES/music-composition-skills/LICENSE) 与 [`NOTICE`](THIRD_PARTY_LICENSES/music-composition-skills/NOTICE)），为中小型/经济型高推理模型补足 50 本权威教材 + 62 首多轨实测语料的知识厚度。

> **选型说明（为什么引入 `music-composition-skills` 而不直接引入 `owoevan-dev/music-skill`）**：
> - 从 `jtydhr88/music-composition-skills` 引入 22 项乐理、配器、结构与风格技能，并改编 1 项混音意图技能，刻意排除了面向 Suno/YuE2 提示词编译的 `mc-workflow` / `mc-render-compile` 等技能，防止与 Music2Idea 的 `m2i` 工作流发生路由冲突。
> - 对 [`owoevan-dev/music-skill`](https://github.com/owoevan-dev/music-skill) 进行核查后，其核心定位是从零合成原创器乐并打包了大量自定义合成脚本及 GPL-3.0 的 Surge XT 宿主脚本（`LICENSES/GPL-3.0-or-later.txt`），与 Music2Idea 自带的跨平台 SpessaSynth SoundFont 实时校谱架构重叠且存在 GPL 协议传染风险，因此未整包合入。

---

## 一、核心层：Music2Idea 原生技能（按任务选择）

| 技能目录 | 核心职责 | 适用场景 |
| :--- | :--- | :--- |
| [`m2i-workspace-workflow`](m2i-workspace-workflow/SKILL.md) | 定位任务、按需读谱、操作边界 | **所有音乐学习/创作对话的第一站** |
| [按需复核与音乐反例](m2i-workspace-workflow/musical-review.md) | 判断何时直接试听、何时取证 | 重复、齐奏、张力、低音、长踏板与力度 |
| [m2i-piano-reduction](m2i-piano-reduction/SKILL.md) | 旋律保护、内声取舍、双手跨度复核 | 整曲改编成钢琴稿 |
| [m2i-technique-study](m2i-technique-study/SKILL.md) | 对照起音、音尾、力度、控制器与录音，查[分乐器写法](m2i-technique-study/instruments.md) | 这首歌用了什么技巧、如何学会并迁移 |
| [m2i-reorchestration](m2i-reorchestration/SKILL.md) | 分谱、八度配置、单线连接与受保护追加 | 重配编制、声部接力、沿原轨续写 |
| [m2i-long-form](m2i-long-form/SKILL.md) | 全曲规划、按句写作、接缝检查与多轨组装 | 长段创作、续写、减少机械重复 |
| [m2i-score-workbench](m2i-score-workbench/SKILL.md) | 跨轨关系、拆分归并、整谱 A/B | 声部跳变、多轨修谱和试听对照 |
| [m2i-grid-alignment](m2i-grid-alignment/SKILL.md) | 网格偏差和小节重拍校正 | 全曲平移、节奏漂移、选择性量化 |
| [m2i-mixer](m2i-mixer/SKILL.md) | 实时混音、批量校验和双版本试听 | 音量、声像、静音、独奏和听感调整 |
| [m2i-note-correction](m2i-note-correction/SKILL.md) | 零散错音与八度修复 | 单个音刺耳、半音偏差、局部跑调 |
| [m2i-dynamics-restoration](m2i-dynamics-restoration/SKILL.md) | 分离后的力度恢复 | 某个鼓件突然冒出、旋律力度塌陷、重复段强弱不一致 |
| [m2i-motif-reconstruction](m2i-motif-reconstruction/SKILL.md) | 重复乐句与移调对照 | 重复段少音、对照主歌、复用乐句 |
| [m2i-voice-continuity](m2i-voice-continuity/SKILL.md) | 跨轨声部连接 | 管乐换轨、忽高忽低、齐奏与串音难区分 |
| [m2i-expression-restoration](m2i-expression-restoration/SKILL.md) | 滑音与表情控制 | 独奏滑音、长音渐强、表情与踏板 |
| [`m2i-acoustic-ears-audit`](m2i-acoustic-ears-audit/SKILL.md) | **代理听觉（Proxy Ears）**：原声 vs MIDI 5 维声学对齐审计与心理声学粗糙度自检 | **判断扒谱准不准、排查听感问题、或 AI 草稿交付前自审时** |
| [`m2i-instrument-choice`](m2i-instrument-choice/SKILL.md) | 根据音区、织体、奏法和原声选择两三种 GM 乐器，整轨换音色并核对 | 选乐器、替换人声、音色不搭 |
| [`m2i-score-restoration`](m2i-score-restoration/SKILL.md) | **整轨或选区精修**：声学 + 乐理双证闭环，用 `m2i patch` 修复跨轨乱跳、分段抢救真实管乐/铜管齐奏、清泛音鬼音与八度/低频碰撞 | **分离转谱完成后，需要按严格乐理将 MIDI 精修至最佳听感时** |
| [`m2i-midi-reading-artifacts`](m2i-midi-reading-artifacts/SKILL.md) | 读懂 `m2i inspect/harmony` + 识别 AI 扒谱鬼音/串音/踏板假象 | 分析任何音频转 MIDI 乐谱时 |
| [`m2i-harmony-catalog`](m2i-harmony-catalog/SKILL.md) | 流行/J-Pop/华语/City Pop/R&B 实战和声手法与 Voicing 快速查表 | 拆解和弦进行、解释听感、做和声变奏时 |
| [`m2i-arrangement-groove`](m2i-arrangement-groove/SKILL.md) | 钢琴织体、鼓组律动、贝斯咬合、段落演进与低频避让快速查表 | 分析伴奏织体、鼓贝配合或 `m2i diff` 对比段落时 |
| [`m2i-music-tutor`](m2i-music-tutor/SKILL.md) | 面向编曲小白的四步人话讲谱法 + AI 味空话黑名单 + 钢琴窗高亮联动 | 讲解乐理、拆解选区手法、写学习笔记时 |
| [`m2i-idea-variation`](m2i-idea-variation/SKILL.md) | 抽离原曲技法 DNA 做合法仿写与变奏与候选复核 | 生成灵感变奏/续写草稿轨时 |

---

## 二、深度百科层：社区权威乐理与风格技能（23 项 `mc-*`，MIT）

以下资料中的风格要求只适用于对应的技法与目标。ARR-SPEC、编号 lint 与豁免表来自上游，不是本项目接口。用 `schema` 查真实参数。

正文中引用的 mc-workflow、mc-sound-design、mc-vocal-direction、mc-symbolic-score、mc-ai-tell-audit 未随项目分发。需要相关能力时按任务查 [工作流](m2i-workspace-workflow/SKILL.md)、[音色与人声](m2i-technique-study/instruments.md)、[读谱](m2i-midi-reading-artifacts/SKILL.md) 或 [重复与返修](m2i-long-form/SKILL.md)。

当 `m2i-*` 速查表之外需要更深的乐理、配器、复调或特定曲风知识时，直接按主题加载对应 `mc-*` 技能：

- **混音意图**：[mc-mix-intent](mc-mix-intent/SKILL.md) 按听感选择第一步操作、核对副作用并做参考曲对比。
- **作曲与和声深化**：[`mc-harmony`](mc-harmony/SKILL.md)、[`mc-progressions`](mc-progressions/SKILL.md)、[`mc-modulation`](mc-modulation/SKILL.md)、[`mc-melody`](mc-melody/SKILL.md)、[`mc-counterpoint`](mc-counterpoint/SKILL.md)、[`mc-development`](mc-development/SKILL.md)
- **曲式、织体与配器**：[`mc-form`](mc-form/SKILL.md)、[`mc-arrangement-arch`](mc-arrangement-arch/SKILL.md)、[`mc-rhythm-groove`](mc-rhythm-groove/SKILL.md)、[`mc-rhythm-section`](mc-rhythm-section/SKILL.md)、[`mc-texture-layering`](mc-texture-layering/SKILL.md)、[`mc-orchestration`](mc-orchestration/SKILL.md)（含管弦与民族管弦乐）、[`mc-case-studies`](mc-case-studies/SKILL.md)
- **9 大曲风专精层**：
  - [`mc-style-chinese-pop`](mc-style-chinese-pop/SKILL.md)（华语流行）
  - [`mc-style-jpop`](mc-style-jpop/SKILL.md)（J-Pop / 动漫歌）
  - [`mc-style-citypop-rnb`](mc-style-citypop-rnb/SKILL.md)（City Pop / R&B / Neo-Soul）
  - [`mc-style-jazz`](mc-style-jazz/SKILL.md)（爵士）
  - [`mc-style-rock-band`](mc-style-rock-band/SKILL.md)（摇滚与乐队 Riff）
  - [`mc-style-hiphop`](mc-style-hiphop/SKILL.md)（嘻哈与节拍）
  - [`mc-style-edm`](mc-style-edm/SKILL.md)（电子舞曲与 Drop）
  - [`mc-style-latin`](mc-style-latin/SKILL.md)（拉丁与 Clave）
  - [`mc-style-cinematic`](mc-style-cinematic/SKILL.md)（影视管弦与 Hybrid）
