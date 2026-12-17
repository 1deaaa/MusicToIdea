# 大模型辅助混音可行性调查

核对日期为 2026 年 12 月 15 日。范围是外部 Agent 操作可编辑工程、按听感提出修改，以及根据参考曲调整分轨。下列结果来自作者报告，未在 Music2Idea 中复现实验。本地 papers 目录保留原始 PDF 和自动提取的文本，表格以 PDF 为准。

| 证据与原文 | 复核位置 | 对产品决策的意义 |
| --- | --- | --- |
| [TOMORI](https://arxiv.org/abs/2610.25344) · [PDF](https://arxiv.org/pdf/2610.25344) | 表 2、第 5.4 节 | 三个模型在明确指令下沿参考方向达到目标幅度 0.5 至 1.5 倍的比例为 85.6% 至 97.1%，抽象指令为 41.3% 至 49.0%。采用 MR-STFT，分母为每种指令中 104 个有可测变化的步骤。测量消融仅 28 例。 |
| [RIME](https://arxiv.org/abs/2607.19605) · [PDF](https://arxiv.org/pdf/2607.19605) | 图 4、表 2、局限性 | 以合成编辑为目标，即使容差为参数先验范围的 25%，抽象指令下零样本参数准确率仍只有 3.6% 至 8.7%。允许多种合理混法时，复原率无法代替主观偏好。 |
| [MixAgent](https://arxiv.org/abs/2610.29093) · [PDF](https://arxiv.org/pdf/2610.29093) | 表 2、第 4.3 节、图 4 | 11 人各评 10 轮，专门训练的系统优于三个通用模型，仍落后于人工原混。听评含随机处理锚点，缺少简单静态平衡组。 |

## 工程证据

按 GitHub 提交记录的 UTC 日期核对。近期活动与混音质量分别判断。

- [Reaper Daemon](https://github.com/wretcher207/reaper-daemon/commit/4eea3bee4b807e6f7fdf7bfb52c26f9b4ac761be) 于 12 月 11 日合入 3.25.0。可借鉴参数回读与改动前后测量。
- [tsov](https://github.com/luolianst/tsov/commit/e711ffb8bf78724255586b7ffddb60d6c79a0b34) 于 12 月 9 日仍有提交。可借鉴人和 Agent 共用工程操作的设计。
- [Sony Research](https://github.com/SonyResearch/Agentic_Music_Post-Production/commit/cfdb8293e44ef046153ee16da78d522b7332c81b) 于 11 月 19 日首次发布。尚无持续维护证据。

## 尚待验证

同一音源、同一段落，比较原始回放、简单静态平衡、通用 Agent、增加技能与测量的 Agent。随机隐藏版本并匹配整体响度。分别询问用户是否满足要求、是否更喜欢、有没有破坏原有动态。记录无改动也合理的样本。若加技能后无稳定收益，保留明确控制与试听，暂缓扩大技能库。
