---
name: m2i-mixer
description: 在 Music2Idea 钢琴窗实际操作混音台。用户要调整乐器音量、左右位置、独奏、静音、伴奏让路、比较混音版本或听不到某轨时先读。提供单轨、批量和恢复示例。
---

# 实时混音操作卡

先读状态，只执行用户要求的操作。用户只问原因时保持只读。所有命令在仓库根目录执行，向创作者只说乐器名、听感目标和试听方式。

## 最短路径

1. 执行 `.\m2i.bat mix status --json`。读取外层 ok，成功后所有字段都在 data 下。使用返回的 `track`，从 0 开始。界面第 01 条对应 0。重名时用 `context --json` 核实激活轨或向用户确认。没有实时会话就提示打开想听的乐谱。
2. 确定唯一修改。音量是绝对百分数，声像是相对原谱的偏移。保留未提到的字段。遇到“更清晰”“宽一点”先读[听感决策卡](../mc-mix-intent/SKILL.md)。
3. 把状态里的 `view` 原样带入写命令。一次提交所有轨。先做带 `--dry-run` 的校验，用户有修改意图时去掉该选项执行一次。
4. 看返回的 tracks 核对目标和其他轨。成功后自动保留修改前的一份设置，告诉用户在相同片段点「交换试听」可来回听。若要继续保留更早的版本，先把那一版的 tracks 手动整理为计划，去掉 name。每次新写入都会刷新比较版本。
5. 停下听取选择。只有用户决定保留时才提示点「写入乐谱」再保存，建议另存副本。CLI 不会写文件。合入 CC7 和 CC10 会取整、截断越界值并重置推子和声像偏移。独奏、总控和 A/B 记忆不写入 MIDI。静音沿用编辑器已有辅助轨标记，保存前恢复临时静音。

## 例子

例中的 1、2 必须替换为实际返回的轨号。以下 PowerShell 每一段独立执行，运行前检查轨名。若命令报错，不继续下一步。

```powershell
$s = .\m2i.bat mix status --json | ConvertFrom-Json
if (!$s.ok) { throw $s.error }
.\m2i.bat mix set --track 1 --volume 90 --pan -8 --view $s.data.view --dry-run --json
if ($LASTEXITCODE) { throw "混音校验未通过" }
.\m2i.bat mix set --track 1 --volume 90 --pan -8 --view $s.data.view --json
```

两条伴奏略微左右展开，一次修改、一步撤销。

```powershell
$s = .\m2i.bat mix status --json | ConvertFrom-Json
if (!$s.ok) { throw $s.error }
$p = '[{"track":1,"pan":-12},{"track":2,"pan":12}]'
$p | .\m2i.bat mix apply --plan - --view $s.data.view --dry-run --json
if ($LASTEXITCODE) { throw "混音校验未通过" }
$p | .\m2i.bat mix apply --plan - --view $s.data.view --json
```

| 目的 | 动作 | 注意 |
| --- | --- | --- |
| 调低一轨 | `mix set --track 1 --volume 85` | 0–150 整数，100 保留原曲线。85 代表设置到 85%，非减 85% |
| 靠右 | `mix set --track 1 --pan 10` | -64 至 63，0 保留原位置，原谱已有偏移时不要保证绝对居中 |
| 静音或独奏 | `mix set --track 1 --mute on` 或 `--solo on` | off 关闭。开启其中之一会取消同轨另一个，其他轨的独奏仍保留 |
| 记住手调前的版本 | `mix store` | 覆盖比较记忆。单轨和批量写入已自动记忆 |
| 听上个版本 | `mix swap` | 先查 comparable，交换一次，再交换回去。保留其他人的手调前先核对版本 |

批量键仅限 track、volume、pan、muted、solo，后两项用 JSON 布尔值。不要给数组加 name，不重复轨号。命令行单轨开关拼作 --mute。每次修改后重新读 view。

## 出错时

- 版本过期、回执超时或切换了工程，重新读状态，核对用户目标，避免重复 swap。不要无条件重试。
- 没声音先检查监听模式是否仅听原声、MIDI 总控、目标轨 muted 和 volume、所有轨的 solo，再查当前片段是否有音符、谱面 CC7/11。只解除造成问题的设置。保留默认静音的辅助轨。
- 用户只要改一小段时别动整轨推子。用 inspect 查看边界与已有控制器，用 schema cc_curve 核对表情曲线能力，先预览再采纳。
- 这里的控制不含 EQ、压缩、混响、LUFS 或自动响度匹配。分轨柱是音符活动提示。总控显示 MIDI 音频的采样峰值，不能据此判断混音好坏。
