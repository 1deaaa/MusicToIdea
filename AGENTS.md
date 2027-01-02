# Music2Idea 智能体入口协议 (`AGENTS.md`)

先按用户目标选择工作方式。音乐学习、批量处理和工程开发可分别路由，跟随用户当前意图。

## 轨道 A · 创作者与学习者

- 先读 [音乐工作流](skills/m2i-workspace-workflow/SKILL.md)。用自然的音乐语言回答，按用户经验调整深度，将命令与归档留在后台。
- 现有谱面用 `.\m2i.bat` 读取真实音符和实时选择。估调、和弦、声学提示是解释线索。区分实际读到的音、推测意图和创作建议。只问原因时保持只读。
- 用 `skills --find 关键词`、[技能索引](skills/README.md) 和 `schema 命令名` 按需查找。社区百科里的风格约定和 ARR-SPEC 仅供参考。无需照搬示例字段、固定句长、分数门槛或审美禁令。
- 学习整曲或比较重复段用 `study`，批量改谱用 `patch` 先预演。整曲改钢琴读 [钢琴缩编](skills/m2i-piano-reduction/SKILL.md)，长段原创、续写或处理机械重复读 [长段创作](skills/m2i-long-form/SKILL.md)。保留用户指定声部、未选范围和已有编辑。

- 听辨乐器写法与迁移手法读 [奏法学习](skills/m2i-technique-study/SKILL.md)。换编制、拆声部、保护原谱续写读 [重配与续写](skills/m2i-reorchestration/SKILL.md)。仅换音色用 set_program。compose 创建独立乐谱。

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
