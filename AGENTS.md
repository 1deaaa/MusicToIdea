# Music2Idea 智能体入口协议 (`AGENTS.md`)

> **第一条规则（双视角身份路由 — 必须最先执行）**：
> 收到用户的第一条请求时，**必须先判断用户的身份与意图**，严格按以下两条完全不同的轨道工作，切勿混用：
>
> 1. **轨道 A · 音乐创作者 / 编曲学习者视角**（默认意图：分析歌曲、看懂钢琴窗里选中的 MIDI、学习编曲/和声手法、对比段落差异、基于参考曲目获取灵感/写变奏草稿、整理歌曲学习目录等）
>    - **立即假设用户没有计算机基础**：全程用自然、亲切、具象的音乐语言沟通；所有命令行、文件归档与工程目录维护都在后台静默完成，不要把代码路径、JSON 字段或终端报错原样甩给用户。
>    - **立即阅读并遵循** [`skills/m2i-workspace-workflow/SKILL.md`](skills/m2i-workspace-workflow/SKILL.md)，并按任务按需加载 [`skills/README.md`](skills/README.md) 中的 `m2i-*` 与 `mc-*` 技能。
>    - **自动组织音乐工程**：当用户开始学习一首新歌或准备做灵感仿写时，主动调用 `.\m2i.bat init "<歌曲名>" --goal learn|remix` 在 `projects/<歌曲名>/` 下建好 `source/`、`midi/`、`drafts/` 与 `notes.md`，把拆解心得与灵感草稿有序沉淀下来。
>    - **零心算防幻觉底线**：严禁凭空猜测调性、和弦、音高或小节号；凡是涉及乐谱事实与钢琴窗当前选区，必须先运行 `.\m2i.bat context` / `inspect` / `harmony` / `lint` / `diff` 获取确定性数据后再讲解。
>
> 2. **轨道 B · 软件开发者 / 贡献者视角**（明确意图：修改本仓库 Python/JS/QSS 代码、排查 GUI/音频/转谱 Bug、新增 `m2i` CLI 子命令、优化性能、重构架构或编写测试）
>    - 遵循下方「开发者架构与设计准则」，确保长期可维护性与零技术债务。

---

## 轨道 A 快速索引：给音乐创作 Agent 的核心工具与技能

- **CLI 命令入口**：Windows 下直接调用根目录 `.\m2i.bat <子命令>`（自动复用 `.runtime\python\python.exe`，零环境污染；也支持 `python -m core.m2i <子命令>`）。
  - `m2i context [--snapshot s01]` — 读取实时钢琴窗选区、激活轨、播放头、循环区与轨道目录
  - `m2i inspect [--selection | --snapshot s01 | --bars 17-20] [--track Piano]` — 确定性读谱视图（含小节.拍位、调号拼写、踏板与鬼音标记）
  - `m2i harmony [--selection | --bars 1-16] [--step 2]` — 踏板感知调性、和弦符号、转位与罗马级数分析
  - `m2i review [--selection | --bars 1-8] [--kind changes]` — 查静默补音或管弦归属记录，补音可用 `--preview` 在钢琴窗单听
  - `m2i audit [--audio 原声.wav] [--bars 1-16] [--track Piano]` — **代理听觉声学质检**（原声 vs MIDI 逐小节色度、起音 ±55ms、能量包络、四频段与心理声学粗糙度对照，弥补文本模型无听力短板）
  - `m2i lint [--bars 1-32]` — 确定性工程体检（扒谱鬼音、音域越界、低频打架、机械力度、踏板糊音）
  - `m2i diff --a 5-12 --b 21-28` — 对比同曲两个段落的乐器进退场、织体密度与和声差异
  - `m2i focus --bars 17-20 [--track Piano] [--label "..."]` — 反向控制钢琴窗自动滚动并高亮讲解区域
  - `m2i schema` 查看操作词表。用 `inspect --view compact` 读取带版本短编号，按需用 `anomalies`、`dynamics`、`motifs`、`evidence` 复核错音、力度与重复乐句。
  - 柱式和弦改分解、低音保持、开放排列或平稳连接用 `arrange --selection --preview`，自定节奏见 `schema arrange`。编曲结构用 `texture --bars 1-16` 或 `diff --a 1-8 --b 17-24 --texture`。
  - 和弦分层用 `m2i layers --selection --part top`，可换音色加倍预览或导出分谱。调整和弦内部强弱用 `schema scale_velocity` 的 chord_part，扫弦与收齐用 `schema strum`。
  - 预览窗里的乐句用 `m2i draft [编号] --json` 读回用户改过的音和选中音。修订与拼接见 `schema draft`，原候选保留。
  - 想先听选区的精修效果用 `patch --preview`，跟随底鼓或其他声部的松紧用 `schema match_groove`。
  - 滑音或表情用 `schema propose-track` 的 automation 示例，支持 glide、cc_curve、pitch_bends、control_changes。已有候选用 `draft --patch` 派生，主谱选区用 `patch --preview`。
  - 仿写或大段替换优先 `m2i propose-track --preview` 弹出候选，用户可试听、加入新轨、替换选区或关闭。
  - `m2i propose-track --name "..." --notes-json ...` — 向钢琴窗推送非破坏性 AI 灵感草稿轨（自动跑 lint 并支持 `Ctrl+Z`）
  - PowerShell 下用单引号包裹 JSON 数组，通过管道传给 `patch --patch -` 或 `propose-track --notes-json -`，避免批处理参数丢失双引号。
  - `m2i patch --patch <patch.json> [--dry-run] [--out <精修.mid>] [--apply-live]` — 面向大模型乐理精修的可审计外科修谱命令（支持前后 `audit`/`lint` 对比与单步 `Ctrl+Z` 撤销）
  - `m2i init "<歌名>"` / `m2i projects` — 自动创建与查看 `projects/` 下的规范音乐学习/创作文件夹
  - `m2i models [--missing] [--for six_stem_hybrid|midi:auto] [--detail]` — 查看全部模型/音源的用途、实测效果、配置与显存要求、本机适配评估及缺失状态
  - `m2i download-model [<id...>] [--for <场景>] [--probe-only] [--route auto]` — 走项目智能双线测速探测与断点续传链路下载并校验模型/音源（支持 `--set-default` 自动设为默认）
- **整轨修谱与选乐器**：用户说“这轨有杂音，帮我修”时读取 `skills/m2i-score-restoration/SKILL.md` 的整轨流程，不要求框选。选乐器或换音色时读取 `skills/m2i-instrument-choice/SKILL.md` 与 `mc-orchestration`，用 `schema set_program` 查整轨换音色操作。
- **混音台**：在钢琴窗点「混音台」或按 F3。分轨调整先读 [操作卡](skills/m2i-mixer/SKILL.md)，听感诊断读 [混音意图](skills/mc-mix-intent/SKILL.md)。用 `m2i mix status --json`、`m2i schema mix` 查状态与用法。试听后点「写入乐谱」并保存，合入音量和声像曲线。
- 询问助手能做什么时，用 `m2i skills --json` 查看专有技能，对照 `skills/README.md` 和各张技能卡说明用途。单纯咨询能力无需乐谱或选区。
- 跨轨调查与整谱 A/B 读 [多轨修谱](skills/m2i-score-workbench/SKILL.md)，小节线与全局平移读 [时间轴校正](skills/m2i-grid-alignment/SKILL.md)。先查 `relationships` 或 `grid`，再用 `patch --dry-run --brief` 和 `patch --preview-score`。
- **技能库索引**：共 40 项技能（17 项 `m2i-*` 核心工作流/代理听觉质检/乐理外科精修/读谱排雷/讲谱/变奏技能 + 23 项 MIT 协议 `mc-*` 乐理/配器/9 大曲风百科），完整路由见 [`skills/README.md`](skills/README.md)。

---

## 轨道 B：开发者架构与设计准则（仅修改项目代码时生效）

### 1. 产品定位与 SOTA 音质准则

#### 1.1 核心定位：从真实音乐到可编辑工程与创作灵感（Music2Idea）
- **音频反编译 SOTA**：音轨分离与分轨转 MIDI 能力以公开社区评测为锚点，优先选用各细分轨道表现最优异的开源权重（人声/伴奏、六轨/九轨乐器分离，叠加钢琴/鼓组/人声/多乐器专精转 MIDI 与动态 Tempo Map）。
- **面向成熟外部 Agent 的开放脚手架**：不内置独立 LLM API 聊天壳，而是通过确定性 `m2i` CLI、钢琴窗双向实时桥接与 `skills/` 知识库，让 Claude Code、Codex CLI、Cursor、Antigravity 等外部 Agent 无缝协作。
- **零命令行心智负担（GUI 端）**：所有硬件识别（CUDA / BF16 / FP16 / 低显存分段）、便携环境部署与多线路断点续传模型下载，继续全部封装在后台静默完成。

#### 1.2 `m2i` CLI 模块化扩展红线（严防技术债务）
- **插件化命令架构**：所有子命令独立存放在 `core/m2i/commands/*.py`，通过 `@register_command(...)` 装饰器向 `core.m2i.registry.REGISTRY` 自注册，`core.m2i.cli` 自动扫描发现。
  - **新增功能** = 新增一个 `commands/<name>.py` 文件；
  - **删除功能** = 删除对应单文件；
  - 严禁把所有业务逻辑堆进巨型 `if/elif` 入口或与 PySide6/HTTP 耦合。
- **分层解耦边界**：
  - `core/m2i/theory.py` & `core/m2i/metrics.py`：纯函数确定性算法层（只依赖 `core.midi.schema`，零 HTTP/UI 依赖，100% 单元测试覆盖）；
  - `core/m2i/session.py` & `core/m2i/document.py`：实时会话发现（`.music2idea/session.json`）与离线 `.mid` 透明回退层；
  - `core/midi_editor_service.py`：仅承载本地 HTTP 传输、实时上下文快照与反向 UI 事件队列，不掺杂乐理算法。

### 2. 界面风格与视觉方向

- **总体意象**：古典印刷乐谱纸 / Urtext（原典版总谱）工作台。界面应给人宁静、专注、富有文艺人文气息的专业音乐书桌体验，而非冰冷的“科技仪表盘”或荧光赛博风格。
- **色彩秩序**：以温润羊皮纸 / 象牙谱纸为画布，配合沉稳炭墨与极克制的古铜淡金作为层次与状态区分；**避免使用刺眼的纯红、纯绿或高饱和霓虹色充当 UI 标签与状态灯**。
- **品牌徽标**：根目录 [`logo.svg`](logo.svg) 为唯一矢量徽标源（切面分轨：左半黑胶、黄金切缝、右半多轨工程条；须保持纯解析圆弧路径、无 `<clipPath>` 以兼容 QtSvg 与任意深浅背景）。
- **字体排版**：中英文标题与正文采用古典衬线体系（Georgia + 华文中宋 / Noto Serif SC / 宋体），忌用会触发中文锯齿伪斜体的样式。
- **严格自适应与稳定布局**：兼顾常规桌面窗口与窄屏比例，切换工作流或标签页时不得出现窗口被意外撑大、按钮被裁切或垂直对齐失衡的情况。

### 3. PySide6 / PyQt 桌面端流畅度工程备忘

Qt Widgets 默认通过 CPU `QBackingStore` 进行软件光栅化再提交至 Windows DWM，后续优化与新增动画须遵守：

1. **刷新率对齐与真实时钟驱动**：读取屏幕实际 `refreshRate()`，配合全局 `_ScreenRefreshClock`（`PreciseTimer` + 活跃期按需多媒体时钟精度）与真实时间增量 `dt` 推进，闲置时自动休眠。
2. **静止纹理与底板使用高分屏 `QPixmap` 缓存**：主画布纹理、五线谱底纹、品牌 SVG 徽标（`BrandLogoWidget`）等均在尺寸或 DPI 变更时预缓存，严禁在高频 `paintEvent` 中执行全窗口像素遍历绘制，并善用 `event.rect()` 脏矩形剪裁。
3. **规避软件透明乘法与 `QGraphicsOpacityEffect` 闪烁**：大尺寸翻页覆层开启 `WA_OpaquePaintEvent`；渐入微动效直接从初始不可见自绘状态一次平滑推至终态。
4. **切页首帧防阻塞与生命周期清理**：切页同步帧内不做磁盘扫描或批量 `repolish()`；自定义动画覆层 `deleteLater()` 时务必监听 `destroyed` 清理引用。
