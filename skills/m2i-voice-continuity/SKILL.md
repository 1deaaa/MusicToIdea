---
name: m2i-voice-continuity
description: 跨轨声部连接。适用于管乐换轨、忽高忽低、齐奏与串音难区分。
---

# 跨轨声部连接

Windows PowerShell 预演时，将补丁数组放在单引号里，通过管道传给 `.\m2i.bat patch --patch - --dry-run --json`。直接把内联 JSON 作为批处理参数可能丢失双引号。

暂存原因 `upper_double` 表示其他声部已有同音，管乐分轨弱，且高音乐句疑似重复。恢复前先查同一时间的其他声部，结合配器判断是否需要同度加倍。原曲中音高明确也可能来自另一种乐器。

`guitar_double` 表示合成器反复与从贝斯分轨接回的电吉他同度起奏。真实叠奏可以用 `review --kind held` 核对后恢复。旧版另存可能丢失该记录。

`other_chord` 表示其他伴奏中反复出现的密集键盘或吉他和弦里，有些音缺少原声依据。用 `review --kind held --track 轨名` 核对原轨，先试听再决定是否恢复。与专轨重名时，暂存来源会加上“其他伴奏 · ”。这些记录和 `other_piano` 都没有峰值分数。旧版可能忽略新原因，跨版本编辑请保留新版导出的原文件。

先用 `review --kind changes --selection --json` 查询选区，离线换成 `--file 原谱.mid --bars 1-8`。这是转谱时的处理记录。正的 strings_db 表示该音谐波在弦乐分轨较强，level_db 是局部整体能量差，margin 为曲内判别值。三者都不能单独判定错轨。target 为空表示仅调整力度。current 缺失时用 inspect 重新定位，已有记录也要检查是否还需要柔化，避免叠加衰减。

1. `inspect --view vertical --include-artifacts` 看目标前后一小节，分别用 `--track` 和 `--view melody` 查音域、呼吸位置、衔接与平行运动。
2. 工程有参考谱时，优先用 `evaluate --file 待查.mid --reference 成品.mid --audio 原声.flac --parts --program 60 --json` 逐轨比较。时间轴完全相同可省略音频。先区分迟入、早断、内部断裂、整音缺失和其他声部的齐奏，不要将异轨同音直接当作跳轨。
   对选区再运行 `support --selection --audio 原声.wav`，看发声能否跨过声部断点。已知对应分轨时加 `--track 轨名 --stem 对应分轨.wav`。双路都弱优先排查虚假音，原曲强而分轨弱时先查遮蔽或分轨遗漏，分轨强而原曲弱时先查齐奏和掩蔽。起音弱而前后持续强时检查断句和长音。音高证据不区分同音齐奏的乐器。再对照原声与两个可疑分轨的 evidence，并检查重复配器。弦乐分部、木管八度加倍、铜管齐奏、合成器叠层都可能同时保留，单凭音高重合不足以删轨。
3. 若单音跳错先用 edit_notes。若确有零散声部错置，优先用 `schema move_notes` 的 view 和 keys 精确指定短编号，可同批分配多轨。用 `inspect --view compact` 核验源轨、目标轨、音色、力度和踏板，曲线随轨保留。整段归并再用小节和音高。预演核对两轨的数量、连续性和相邻音，同音重叠或整段换配器优先试听候选。

命令由根目录 `.\m2i.bat` 执行。遵循工作流总纲，分析请求只读。修改先 `patch --patch 文件 --dry-run --json` 核对范围，再用同一补丁执行并读回。
