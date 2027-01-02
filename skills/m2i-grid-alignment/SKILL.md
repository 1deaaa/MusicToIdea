---
name: m2i-grid-alignment
description: 区分全曲偏移、小节线错位、局部抢拍与速度漂移，按锚点校正网格或批量移动音符。
---

# 节拍与时间轴

先读 `./m2i.bat context --json` 确认谱名、拍号和速度。只分析时不写入。以下数组分别使用。

1. `./m2i.bat grid --drum kick --window 8 --json`，再对照 `grid --track 1 --subdivision 2`，核对开头、中间、尾段。median_ms 为起音相对最近网格的中位偏差，正值偏晚。mad_ms 衡量离散程度。偏移超过半格会折回。弱起、切分、摇摆、预拍和稀疏底鼓都可能误导，不能把首音自动当强拍。
2. 用 inspect、texture、harmony 和原声确认强拍落点。若声音和原声吻合但小节线错位，优先修网格。若是预览线与声音不同步，先排查播放时钟，不改 MIDI。
3. 按证据选择一类操作，先 `patch --patch 文件 --dry-run --brief --json`。对照原声和鼓、贝斯的配合，必要时加 --audit 并用 --verify-bars 限定声学检查范围。

| 目标 | 示例 |
|---|---|
| 第二小节首拍在原声 2.1 秒，第六小节在 10.2 秒 | `[{"op":"align_grid","anchors":[[2,2.1],[6,10.2]]}]` |
| 所有音符和控制曲线推迟 80 毫秒 | `[{"op":"shift_score","milliseconds":80}]` |
| 一轨四小节提前十六分音符 | `[{"op":"shift_notes","track":1,"bars":"5-8","beats_delta":-0.25}]` |
| 只把选中音符向最近十六分网格移动一半 | `[{"op":"quantize_notes","track":1,"selection":true,"subdivision":4,"strength":0.5}]` |

- 网格校正固定第一小节为零秒，指定第二小节及之后的首拍秒数。保留变拍号与音符秒数，锚点之间换为分段恒速。默认从末锚点恢复旧速度图，指定 tail_bpm 后尾段恒速。遇到弱起请确认后续完整小节的重拍。不能用速度图处理的自由前奏先保留。
- milliseconds 和 beats_delta 二选一，后者按四分音符计。全谱平移包括静音轨、踏板、弯音、暂存音，不移动绑定音频。越过零点会拒绝。局部平移和量化只动音符，另查踏板、表情和弯音。操作按数组顺序执行，变更网格后小节筛选使用新网格。
- 通过 `--preview-score` 在原播放位置听 A/B。网格调整只改节拍时打开节拍器核验，画面在采纳后更新。用 `context`、`grid`、`inspect` 读回核对，离线导出后检查 MIDI tick 舍入误差。
