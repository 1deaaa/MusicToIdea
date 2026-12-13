# Music2Idea — 音频分轨、智能扒谱与 AI 音乐灵感工作台

基于 `PySide6 6.8.2` + `audio-separator 0.48.0` 构建的 Windows 便携式 **多轨音频分离 + 分轨专精转 MIDI 乐谱 + 面向 AI Agent 的 `m2i` 音乐拆解/启发脚手架** 一体化工作台（原名 ScoreStem Studio / RoFormer Studio，采用古典印刷乐谱纸 / Urtext 视觉设计）。

核心理念：**从真实好音乐出发（music2idea）**——把任意成品音频反编译为高纯度分轨与精确多轨 MIDI 工程，通过内置 GPU 钢琴卷帘与 **`m2i` CLI + 35 项音乐技能库（`skills/`）**，让 Claude Code、Codex CLI、Cursor、Antigravity 等外部成熟 Agent 零幻觉读懂乐谱、用人话帮编曲新手拆解大师手法，并抽离技法 DNA 派生可试听的原创灵感草稿。

---

## 一、开源协议与“非商用”条款适用边界（必读）

本项目代码本身采用 **MIT** 协议完全免费开源；集成的第三方预训练模型权重版权归各自原作者所有，具体协议如下：

| 协议类型 | 包含模型 | 适用边界与限制说明 |
| :--- | :--- | :--- |
| **MIT**（可商用软件集成） | `Leap Xe`、`Karaoke Anvuew`、`Transkun V2`、`OpenVPI GAME v1.0.3`、`Beat This! final0` | 允许个人、研究及符合协议署名要求的各类使用与衍生集成。 |
| **CC BY-NC-SA 4.0**（非商用·相同方式共享） | `BS-Rofo-SW-Fixed`（六轨分离）、`ADTOF Frame_RNN ONNX`（鼓组扒谱） | **限制对象是“模型权重本身及直接售卖该模型能力的软件/服务”**：禁止将权重文件本身或其微调衍生权重用于商业售卖、打包进付费闭源软件或作为收费 SaaS / API 在线服务对外盈利；如需衍生分发权重须以相同协议开源。 |
| **CC BY-NC 4.0**（推理代码 MIT · 权重非商用） | `MuScriptor Small / Medium / Large`（吉他/贝斯/多乐器） | **同上**：限制将预训练权重或基于该权重封装的产品/API 直接商业化变现。 |

> **给音乐制作人与创作者的澄清说明**：
> - 上述 **NonCommercial（非商用）条款约束的是对模型权重及 AI 工具本身的商业售卖/收费服务打包行为**，并非禁止音乐人使用本免费桌面工具进行个人练习、听音扒谱、编曲参考等日常辅助创作。
> - **版权与合规提示**：对第三方受版权保护的商业发行歌曲进行分轨、扒谱或二次加工时，请创作者自行遵守原作品词曲及录音制品著作权法；若您需要开发商业软件或对外运营商业收费服务，请勿包含上述 `CC BY-NC` / `CC BY-NC-SA` 权重（可仅保留纯 `MIT` 模型组合或联系原作者单独获取商业授权）。

---

## 二、核心模型矩阵与“各音轨最佳 SOTA”对照

### 1. 音频分离模型（RoFormer SOTA）

| 适用场景 | 模型名称 | 权重文件 | 协议 | 参考体积 |
| :--- | :--- | :--- | :--- | :--- |
| **人声 / 伴奏 · 最佳** | **Leap Xe** | `bs_leap_xe_voc.ckpt` | MIT | ~255.4 MB |
| **6 轨全乐器 · 最佳** | **SW-Fixed** | `BS-Rofo-SW-Fixed.ckpt` | CC BY-NC-SA 4.0 | ~667.0 MB |
| **主唱 / 和声 · 最佳** | **Karaoke Anvuew** | `karaoke_bs_roformer_anvuew.ckpt` | MIT | ~195.0 MB |

### 2. 转 MIDI 模型与分工

| 目标音轨 | 推荐模型 | 权重 / 尺寸选择 | 核心优势 | 协议 |
| :--- | :--- | :--- | :--- | :--- |
| **钢琴轨（最佳）** | **Transkun V2** | 随 `transkun==2.0.1` 内置 (`2.0.pt`) | Neural Semi-CRF 事件级扒谱，MAESTRO F1 98.3%+，保留力度与 CC64 延音踏板 | MIT |
| **打击乐** | ADTOF + [Dettato Drums](https://huggingface.co/kobimusic/dettato-drums) | 约 2.1 MB + 20.2 MB | 按起音覆盖和管弦乐证据选择鼓件。定音鼓保留音高，单独导出。建议提供 44.1 kHz 或以上的录音 | CC BY-NC-SA 4.0 / Apache-2.0 |
| **人声** | OpenVPI GAME + Dettato Notes | GAME Small / Medium / Large | 主旋律由 GAME 负责，总人声分轨有持续复音和局部漏音时复核合唱 | MIT / Apache-2.0 |
| **合谱校验** | [Dettato Notes](https://huggingface.co/kobimusic/dettato) | 约 61.2 MB，与人声共用 | 在原曲检测起音，重新检查分轨合并时舍弃的候选 | Apache-2.0 |
| **吉他 / 贝斯 / 其他轨（最佳）** | **MuScriptor** *(兼全曲直出兜底)* | `Small (393M)` / `Medium (1.14G)` / `Large (5.09G)` | 支持 36 类乐器条件锁定避免误识别；仅在手动跳过分轨时才作为整曲兜底 | 代码 MIT / 权重 CC BY-NC 4.0 |
| **拍速 / 小节线（可选）** | **Beat This! final0** | `models/midi/beat_this-final0.ckpt` (~77.3 MB) | 写入真实动态 Tempo Map；本地未装或离线时秒退为恒定拍速导出，绝不卡死 | MIT |

---

### 合谱与逐音校订

模型中心的推荐组合包含两套 Dettato 权重。下载无需注册，校验后使用本地文件推理，无需向外部服务上传音频。建议使用显存 8 GB 及以上的 NVIDIA 显卡和性能较好的 CPU。部分较旧显卡不支持原生 BF16，独立检测器会使用 CPU。选择 MuScriptor 的尺寸时还要考虑显存占用。

- 合并总谱时，混音与分轨共同支持的缺失音符会进入 **Recovered notes** 轨。默认用较轻的钢琴音色试听，可以单独静音。它代表音高与起音候选，原曲配器需另行核对。
- 总谱每 15 个旋律通道使用一个新 MIDI 端口。导入其他软件时请检查多端口支持。项目钢琴窗可识别辅助静音标记，普通播放器可能把静音轨也播放出来。
- 外部 Agent 可以通过 `m2i inspect --include-artifacts --json` 读取音符，再使用 `m2i patch --dry-run` 核对修改。逐音操作使用 `edit_notes`，离线输出保留原事件的时间轴，实时修改支持单步撤销。详见[精修技能](skills/m2i-score-restoration/SKILL.md)与[评测记录](review/orchestral-amt/results.md)。

## 三、双工作台与「全曲一键 SOTA」智能编排

1. **Ⅰ. 分轨与联动扒谱**：
   - 保留全部 5 种分层分离工作流（2 轨人声伴奏、6 轨直出、6 轨高质量混合、主唱和声、9 轨全拆解）。
   - 勾选 **“分离完成后同步导出各轨 MIDI 乐谱”**，即可在导出高纯度分轨音频的同时自动调用各轨最佳 SOTA 模型转写 `.mid` 并合成 `*_Full_Score.mid`。
2. **Ⅱ. 一键转 MIDI 乐谱（全曲 / 单轨）**：
   - **全曲一键 SOTA（默认推荐）**：丢入整首混音后，软件**不会**无脑全部丢给通用大模型，而是自动执行：**第 1 步高纯六轨分离 (`Leap Xe + SW-Fixed`) → 第 2 步各轨分别直通最佳专精 SOTA（人声→`GAME + Dettato`、钢琴→`Transkun V2`、鼓组→`ADTOF + Dettato`、吉他/贝斯/其他→`MuScriptor`）→ 合成多轨总谱 `*_Full_Score_SOTA.mid`**（默认自动清理临时中间音频，也可勾选同时保留分轨音频；仅当主动勾选“跳过分轨”时才由 `MuScriptor` 单模型兜底）。
   - **单轨专精直转**：已有单乐器音频时，直接点选「钢琴 / 鼓组 / 人声 / 吉他 / 贝斯」，免分离直通对应最佳 SOTA。
3. **显卡代际自适配与实时显存预估**：
   - 自动识别 Blackwell / Ada / Ampere（默认启用 **BF16**）、Turing（**FP16**）或 CPU/ONNX 模式；日常通过「自动最强 / 均衡 / 省显存」三档一键切换，实时显示预估峰值显存，细项收纳在底部可折叠高级微调抽屉中。

---

## 四、一键安装与模型获取

1. 双击根目录 **`Music2Idea.exe`**（要求 Windows 10 1809 及以上 64 位系统，免装额外运行时），图形化启动器会依据 `config/runtime.json` 自动部署 `.runtime/` 便携环境（不污染系统 Python、不依赖 PowerShell / tar）。
2. 打开 **「Ⅲ. 引擎与音源」** 按需获取分轨/转谱模型与专业 SoundFont 音源：
   - 同系列多尺寸（`OpenVPI GAME` 与 `MuScriptor` 的 `Small / Medium / Large`）已合并在一张卡片内自由切换；
   - 支持 **智能双线（自动测速）**、**国内镜像 (`hf-mirror` / `gh-proxy`)**、**海外官方** 断点续传，以及 **123 网盘下载后直接拖入归位**。

---

## 五、面向成熟 AI Agent 的 `m2i` 脚手架与技能库（Vibe Music）

Music2Idea 不内置独立 API 聊天框，而是直接为你常用的 **Claude Code / OpenAI Codex / Cursor / Antigravity** 提供开箱即用的音乐工程脚手架：

1. **双视角 [`AGENTS.md`](AGENTS.md)**：自动识别用户意图——聊代码走开发者规范；聊音乐则自动切入零计算机门槛的音乐导师视角，并调用 `.\m2i.bat init "<歌名>"` 自动建档整理工程目录。
2. **钢琴窗和 Agent 联动**。框选音符后直接切到 Agent 说“帮我分析一下这个”。局部修谱会在钢琴窗彩色标出，可用 Ctrl+Z 撤销。仿写和整体替换时，Agent 可用 `propose-track --preview` 在选区旁展示候选。试听后选择加入新轨、替换选区或关闭。详见[修谱与试听指南](skills/m2i-workspace-workflow/SKILL.md)。
3. **确定性乐理与代理听觉引擎（`core/m2i/`）**：内置 `context`、`inspect`、`harmony`、`audit`、`lint`、`diff`、`focus`、`propose-track`、`init`、`projects` 等插件化子命令——既把调性、踏板合并和弦、罗马级数与鬼音检测交由确定性代码计算，又通过 **`m2i audit` 声学对照（CQT Chroma / ±55ms Onset / RMS 包络 / 四频段 / Plomp-Levelt 粗糙度）** 弥补文本大模型没有真实听力的短板。
4. **35 项内置音乐技能（[`skills/`](skills/README.md)）**：包含 13 项 Music2Idea 原生技能（含专门的 [`m2i-acoustic-ears-audit`](skills/m2i-acoustic-ears-audit/SKILL.md) 代理听觉质检技能），以及 22 项 MIT 协议完整引入的社区权威乐理与 9 大曲风技能（源自 `jtydhr88/music-composition-skills`）。

### 立体声补音试听

安装 Dettato 有调音符模型后，合并多轨总谱时会自动复核原声。双声道需具有足够的独立信息，主谱至少含两条开启的有调轨。补音参考保存在 MIDI 的音序器专用事件里，默认不发声。第三方软件重新导出时可能丢弃这部分记录，请保留项目原谱。

- 钢琴窗出现「补音参考」时，按「叠听」随主谱试听，再按一次关闭。框选音符后按「听片段」可单听这段参考并加入新轨。未框选时使用循环区，否则从下一处候选起取八秒。加入后可用 Ctrl+Z 撤销。
- 可以向 Agent 说「看看这段是不是漏了几个音」或「这个号声为什么这么突兀」。它可以用 `review --selection` 核对补音，或用 `review --selection --kind changes` 追溯转谱时调整过的铜管力度和归属。按需用 `review --selection --preview` 试听当前页，确定后再写入。
- PowerShell 传入 JSON 时，推荐以单引号包裹数组，经管道交给 `patch --patch -` 或 `propose-track --notes-json -`。

旧版文件或外部总谱没有内嵌记录时，有同一录音时间轴的双声道原曲和总谱时，可让 Agent 尝试补音。下载好 Dettato 有调音符模型后可离线运行。以下命令只处理前八小节，省略 `--bars` 会检测整曲。

```powershell
.\m2i.bat stereo-review --file "总谱.mid" --audio "原曲.flac" --bars 1-8 --out "补音试听.mid"
```

工具对比左右声道相加和相减后的起音。找到候选时，副本新增一条可静音的 Stereo support 轨，钢琴音色用于试听。请特别核对高八度是否只是泛音。保留原谱和原始 MIDI 消息，输出文件必须使用新名称。详见[管弦乐评测记录](review/orchestral-amt/results.md)。
