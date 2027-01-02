---
name: m2i-piano-reduction
description: 把整首多轨 MIDI 改成钢琴曲。保留旋律和低音，分段减法、配置内声、复核跨度与接缝。
---

# 从乐队谱到钢琴稿

改成钢琴加独奏、四手联弹或其他编制时先按 [声部重配](../m2i-reorchestration/SKILL.md) 分清演奏者。迁移拨弦、长弓或管乐气口前，查 [奏法与触键](../m2i-technique-study/instruments.md)，决定由触键重音、分解、留白或踏板体现原来的作用。

目标是听得出原来那条旋律和重要回应，双手有空间呼吸。用户只问做法时保持只读。音频先转谱，已有 MIDI 沿用原时间轴。

1. 用 `context --json` 找轨号和范围，`study --size 4 --json` 看进退、音区与回归。按实际句长调整 size。用 `inspect --bars 具体范围 --view vertical` 抽查主旋律交接、低音和重叠。没有人声时也可能由乐器领奏。仅凭轨名、最高音或能量不能断定主旋律和副歌。
2. 旋律、低音各选一条，全部音符保留。混合轨、分散在多轨的旋律先用 layers、move_notes 或 split_track 在副本整理，复核漏掉的单音与换轨点。保留旋律是硬要求时不要把其中一段塞入可删减的和声轨。只有单旋律时先说明缺伴奏，转到长段创作卡构思。
3. 只把适合删减的和声或副旋律交给 harmony。先试一版，再按需要改少量位置。sparse 只留外声起音，full 最多三个内声同时响，普通段最多一个。它们都从现有音里挑，不会自动创作结尾或补齐缺音。

假设已核实 0 旋律、1 低音、2 和声、3 鼓、4 可取舍的回应，主歌 1–8，副歌 17–24，末尾 31–32 留白。数字和文件名按实际替换。以下每行独立运行。

```powershell
.\m2i.bat piano --file input.mid --melody 0 --bass 1 --harmony 2,4 --sparse 1-8,31-32 --full 17-24 --out piano.mid --json
.\m2i.bat study --file piano.mid --bars 1-32 --size 8 --json
.\m2i.bat lint --file piano.mid --bars 16-18 --json
```

不加 out 或 preview 仅看报告。实时用 `piano --melody 0 --bass 1 --harmony 2 --preview` 对比，采纳会替换整谱。不要在预览未采纳时查主谱并声称查了候选。离线每次另存新文件。用 `schema piano` 查参数，不要猜测 patch 开关。

看 before、after 中的跨度 span、同键 same_key、音域 range 和低音二度 low_second。未发现静态风险也需要检查快速跳进、指法、踏板与音色。旋律和低音自身有冲突时报告位置。原控制器和弯音未移植。听一次主旋律交接、一次高潮入口和尾句，若缩编抹掉了关键回应，用局部补丁恢复，避免把每段都写成同一种分解和弦。
