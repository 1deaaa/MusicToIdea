---
name: m2i-note-correction
description: 零散错音与八度修复。适用于单个音刺耳、半音偏差、局部跑调。
---

# 零散错音与八度修复

1. 运行 `anomalies --selection`，离线改用 `--file 文件 --bars 1-8`。候选是线索，先看相邻小节的 `inspect --view melody --include-artifacts`，再用 `--view vertical` 和 `harmony --local` 对照同时发声的低音与和弦。
2. 有对齐音频时先用 `support --selection --audio 原声.wav` 批量复核，离线可用 `support --bars 1-8 --track 轨名 --audio 原声.wav`。有同时间轴的对应分轨时，加上 `--stem 管乐.wav --track horn` 一次查两路。只选实际属于该分轨的轨道，核对起点、速度和长度。双路模式的 `weak_both` 优先列出原声和分轨均弱的短音，`weak_count` 是分页前总数。先对照 `original` 的第二个数（持续）和前后乐句，避免把齐奏或渐强的弱起当成杂音。按原音综合证据从弱到强返回，`--limit` 控制条数。每对分数依次表示起音和随后约 160 毫秒的持续。起音弱、前后持续强时，先查长音被切碎的可能。上下八度同时强时先查加倍。分数低也可能来自遮蔽、弱奏或速度偏差，不能据此批量删除、移轨或改八度。版本变更后重新读取。
   再把实际候选加入比较，例如用 `evidence --view 版本 --id n7 --candidate Bb4 --audio 原声.wav --audio 分轨.wav`。检查基频和谐波，注意短音频率分辨率、邻轨倍频、弯音和分离漏音。不能从单个峰认定声部归属。
3. 讲解时按 harmony 的 template_roles 区分和弦根音、转位低音和延伸音。chord_tones 才是本窗口实际观察到的和弦音。多数表决仅提供假设，频谱与走向支持原音时保留，不臆断串音来源。
4. 同一位置多次重复、前后旋律走向及和声共同支持时才修。经过音、倚音、蓝调音、调式借用、重复句尾变化要保留。没有把握就指出听辨位置。
5. 漏音先查 `review --kind held --selection --json`。暂存原音不在主谱，保留原轨、音色、力度和两路证据。与 `review --kind notes` 的待补候选分开。用 `--track 轨号 --preview` 单听原声部。用户要求恢复时，按刚返回的 h 编号和 version 运行 `review --kind held --restore h3,h6 --version 当前版本`，每次同一原轨。再读回原轨和暂存清单，旧编号不可复用。冲突时先核对当前轨，避免新增重复音。
6. 使用一条 `edit_notes`，多个修改放进 edits。例 `[{"op":"edit_notes","view":"实际版本","edits":[{"key":"n7","set":{"pitch":"Bb4"}}]}]`。只改目标字段。

命令由根目录 `.\m2i.bat` 执行。遵循工作流总纲，分析请求只读。修改先 `patch --patch 文件 --dry-run --json` 核对范围，再用同一补丁执行并读回。
