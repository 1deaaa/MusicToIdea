---
name: m2i-note-correction
description: 零散错音与八度修复。适用于单个音刺耳、半音偏差、局部跑调。
---

# 零散错音与八度修复

1. 运行 `anomalies --selection`，离线改用 `--file 文件 --bars 1-8`。候选是线索，先看相邻小节的 `inspect --view melody --include-artifacts`，再用 `--view vertical` 和 `harmony --local` 对照同时发声的低音与和弦。
2. 有对齐音频时把实际候选加入比较，例如用 `evidence --view 版本 --id n7 --candidate Bb4 --audio 原声.wav --audio 分轨.wav`。检查基频和谐波，注意短音频率分辨率、邻轨倍频、弯音和分离漏音。不能从单个峰认定声部归属。
3. 讲解时按 harmony 的 template_roles 区分和弦根音、转位低音和延伸音。chord_tones 才是本窗口实际观察到的和弦音。多数表决仅提供假设，频谱与走向支持原音时保留，不臆断串音来源。
4. 同一位置多次重复、前后旋律走向及和声共同支持时才修。经过音、倚音、蓝调音、调式借用、重复句尾变化要保留。没有把握就指出听辨位置。
5. 使用一条 `edit_notes`，多个修改放进 edits。例 `[{"op":"edit_notes","view":"实际版本","edits":[{"key":"n7","set":{"pitch":"Bb4"}}]}]`。只改目标字段。

命令由根目录 `.\m2i.bat` 执行。遵循工作流总纲，分析请求只读。修改先 `patch --patch 文件 --dry-run --json` 核对范围，再用同一补丁执行并读回。
