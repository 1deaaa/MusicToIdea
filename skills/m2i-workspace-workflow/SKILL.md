---
name: m2i-workspace-workflow
description: Music2Idea 创作者入口。识别谱面范围、选择批量工具、核实结果，区分读谱、编辑与创作。
---

# 先判断用户需要什么

默认用通俗的音乐语言，适配用户实际经验。讲解时给能找到、能听辨的证据。除非用户要命令，操作与文件管理在后台完成。纯咨询和已有输入足够的乐理问题可以直接回答。只问原因不修改谱面，不强制切换视图。

从根目录运行 `.\m2i.bat`，用 `--json` 读取结果和错误。查看能力用 `skills --json`、`skills --all --find 关键词` 或 [索引](../README.md)。`schema --brief` 分列命令和补丁操作。参数不确定先查 `schema 命令名` 或 `schema 操作名`，不要编造开关。优先选择直接完成任务的批量操作。

## 选择正确对象

- 实时用 `context --json` 核对谱名、轨号、选区和候选。离线给分析命令加 `--file 文件.mid`。选区、实时试听和混音需要打开钢琴窗。锚点用 `--snapshot s01`，它记录选择和播放位置，音符内容仍来自当前版本。
- “这轨”按整轨处理，忽略旧选区。“这里”“选中的音”才限定选区。目标缺失或不唯一时先定位，不扩大范围。轨号从 0 起，小节与拍位从 1 起，时值按四分音符计，start、end 为秒。
- 针对现有谱面引用事实前查实际数据。整段先 `study --size 4`，改变 size 看不同长度的回归，必要时 `diff --texture`。局部用 `inspect --view compact --include-artifacts` 配合 --bars 或 --selection，按 next_offset 翻页。控制器看 events，纵向关系看 vertical。仅在和声有关时用 harmony，其 --selection 取选区所在小节的合奏，--local 仅改变估调范围。
- 调性、和弦、伪影与声学指标属于估计，低置信时给出有证据的不同解释。无音高证据时不报调。分析转谱先核对可疑音，不把重复误差当作作曲意图。听过音频才描述实际听感。需要定位时可用 focus。

## 按任务取工具

- 这首歌怎么演奏、如何学特定乐器的写法读 [奏法学习](../m2i-technique-study/SKILL.md)，用 study --techniques 定位例子。重配编制、提取内声、保留原谱续写读 [重配与续写](../m2i-reorchestration/SKILL.md)。只换音色、保留音符和表情时用 set_program。

- 学习新歌或开始改编、原创时，用 `init "工程名" --goal learn` 建立学习目录，改编用 remix，原创用 compose。心得写入 notes.md，候选放 drafts。已有同一工程时优先复用。
- 全曲改钢琴读 [钢琴缩编](../m2i-piano-reduction/SKILL.md)。长乐段、从零组装多轨、续写或机械重复读 [长段创作](../m2i-long-form/SKILL.md)。局部改写、分解和弦、分层和候选拼接读 [变奏](../m2i-idea-variation/SKILL.md)。
- 整轨杂音或错音读 [修谱](../m2i-score-restoration/SKILL.md)，单音用 [逐音核对](../m2i-note-correction/SKILL.md)，静默补音与暂存查 review。音色用 [选乐器](../m2i-instrument-choice/SKILL.md)。多轨归属或整谱试听读 [多轨修谱](../m2i-score-workbench/SKILL.md)，时间偏移读 [网格校正](../m2i-grid-alignment/SKILL.md)。
- 需要对照原声时读 [声学审计](../m2i-acoustic-ears-audit/SKILL.md)。混音读 [混音台](../m2i-mixer/SKILL.md)，先查 mix status。模型资源用 models --missing，下载限用户要求的范围。
- 乐理与风格卡提供听辨线索和可选做法。跨卡冲突时以实际声音、用户目标和授权为准。社区卡的 ARR-SPEC、豁免表及 lint 编号不属于本项目接口。

## 执行与恢复

只想听候选时可以直接预览。按用户目标选择能改变决定的检查，允许不做音乐性体检。推送不会自动跑 lint、原声对照或重复分析。担心合奏时用 propose-track --preview --lint，想事后看用户改过的单条候选用 draft 编号 --lint。修谱前后按需给 patch 加 --lint 或 --audit。遇到重复、摩擦、加倍、等力度等争议，查 [按需复核与音乐反例](musical-review.md)。

明确要求修改时用 `patch --patch 文件 --dry-run --json` 核对差异，限定轨和范围。选区操作加 selection，短编号带原 view，过期就读回重做。批量操作合并到同一个补丁，避免逐音往返。核对目标仍相同后，实时用 --apply-live，离线用 --file 和 --out 另存。只试听用 --preview 或 --preview-score。PowerShell 下 JSON 可通过管道传入 --patch -。

替换乐句优先 `propose-track --preview`，不加 --preview 会在实时会话请求新增轨。按 preview_id 查 context 的 previews，入队不表示生效。用户改过草稿后用 draft 编号读取当前音符、picked 和 view，派生保留旧稿。主谱和草稿分开检查，未采纳时不把主谱检查结果算给候选。交付前读回目标文件或谱面，只陈述已验证的变化。
