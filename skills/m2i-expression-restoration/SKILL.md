---
name: m2i-expression-restoration
description: 滑音与表情控制。适用于独奏滑音、长音渐强、表情与踏板。
---

# 滑音与表情控制

1. 用 `inspect --view events` 查起止秒和自动化。automation 行为秒、轨号、类型和值。音符力度只影响起音，长音呼吸优先用 CC11。CC1 常用于调制，CC7 为音量，CC64 为延音。
2. 用户想让单音滑向目标音时，检查前后音程和音源弯音范围。例 `[{"op":"glide","track":0,"start":0.12,"end":0.32,"semitones":1,"curve":"smooth"}]`。以默认 ±2 半音计算，保持到音尾复位。遇到和弦、鼓、踏板、RPN 或弯音冲突时停止，不能改动同通道其他音。
3. `schema cc_curve` 支持 linear、smooth、ease_in、ease_out。曲线会替换区间内同号控制器，尾值持续有效，检查后续段落并按需补回原值。CC64 需检查松踏板。用支持弯音和控制器的音源试听。

命令由根目录 `.\m2i.bat` 执行。遵循工作流总纲，分析请求只读。修改先 `patch --patch 文件 --dry-run --json` 核对范围，再用同一补丁执行并读回。
