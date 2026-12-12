---
name: m2i-voice-continuity
description: 跨轨声部连接。适用于管乐换轨、忽高忽低、齐奏与串音难区分。
---

# 跨轨声部连接

1. `inspect --view vertical --include-artifacts` 看目标前后一小节，分别用 `--track` 和 `--view melody` 查音域、呼吸位置、衔接与平行运动。
2. 对照原声与两个可疑分轨的 evidence，并检查重复配器。弦乐分部、木管八度加倍、铜管齐奏、合成器叠层都可能同时保留，单凭音高重合不足以删轨。
3. 若单音跳错先用 edit_notes。若确有声部错置，用 `schema move_notes` 限定源轨、目标轨、音高、小节。预演核对两轨的数量、连续性和相邻音，同音重叠或整段换配器优先试听候选。

命令由根目录 `.\m2i.bat` 执行。遵循工作流总纲，分析请求只读。修改先 `patch --patch 文件 --dry-run --json` 核对范围，再用同一补丁执行并读回。
