---
name: m2i-dynamics-restoration
description: 分离后的力度恢复。适用于某个鼓件突然冒出、旋律力度塌陷、重复段强弱不一致。
---

# 分离后的力度恢复

1. 用 `dynamics` 和 `inspect --view velocity` 分辨同一鼓件或同一声部的重拍、反拍和幽灵音。核对前后两句及同拍的其他轨。分离串音可使力度虚高，连奏和长音还需检查 CC11。
2. 单处先用 edit_notes。批量先 `schema repair_velocity`，限定 bars、track 和 pitches 或 drum。例 `[{"op":"repair_velocity","track":1,"bars":"3-6","drum":"closed_hat","strength":0.65}]`。仅比较附近至少三个形态相似的小节，同键同拍以外还要有至少两处可比位置。先扣除乐句整体力度变化，再看中位数和绝对偏差。缺参考时保留。
3. 同构段落可用 match_velocity 指定 reference_bar。主动塑造渐强才用 velocity_ramp，整体调节用 scale_velocity。检查起止、填花、鬼音、重音移位和段落对比，避免全曲拉平。

命令由根目录 `.\m2i.bat` 执行。遵循工作流总纲，分析请求只读。修改先 `patch --patch 文件 --dry-run --json` 核对范围，再用同一补丁执行并读回。

### 跟随同一段里的其他声部

用户希望贝斯贴着底鼓、和弦跟着节奏吉他时，先查轨号和选区。用 `schema match_groove` 查看参数。目标为第 1 轨，底鼓在第 2 轨的示例为

```json
[{"op":"match_groove","track":1,"selection":true,"reference_track":2,"reference_drum":"kick","strength":0.6,"velocity_strength":0}]
```

先用 `patch --dry-run` 看每项 metrics。matched / groups 是匹配起音组数与目标总数，median_lag_ms 为正表示目标偏后。辨别有意拖拍，匹配稀少或偏差本来很小时保留原演奏。只对双方互为最近且距离在窗口内的起音生效，默认 65 毫秒。不同声部的力度基准不同，默认保留力度，用户明确希望跟随重音时再设 velocity_strength。用 `patch --preview` 比较合奏和原谱，用户要求直接应用时才写入。不同段落的同构句用 match_velocity。
