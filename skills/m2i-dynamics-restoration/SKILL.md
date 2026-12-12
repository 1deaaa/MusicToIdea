---
name: m2i-dynamics-restoration
description: 分离后的力度恢复。适用于某个鼓件突然冒出、旋律力度塌陷、重复段强弱不一致。
---

# 分离后的力度恢复

1. 用 `dynamics` 和 `inspect --view velocity` 分辨同一鼓件或同一声部的重拍、反拍和幽灵音。核对前后两句及同拍的其他轨。分离串音可使力度虚高，连奏和长音还需检查 CC11。
2. 单处先用 edit_notes。批量先 `schema repair_velocity`，限定 bars、track 和 pitches 或 drum。例 `[{"op":"repair_velocity","track":1,"bars":"3-6","drum":"closed_hat","strength":0.65}]`。仅比较附近至少三个形态相似的小节，同键同拍以外还要有至少两处可比位置。先扣除乐句整体力度变化，再看中位数和绝对偏差。缺参考时保留。
3. 同构段落可用 match_velocity 指定 reference_bar。主动塑造渐强才用 velocity_ramp，整体调节用 scale_velocity。检查起止、填花、鬼音、重音移位和段落对比，避免全曲拉平。

命令由根目录 `.\m2i.bat` 执行。遵循工作流总纲，分析请求只读。修改先 `patch --patch 文件 --dry-run --json` 核对范围，再用同一补丁执行并读回。
