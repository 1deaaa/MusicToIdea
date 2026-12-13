---
name: m2i-arrangement-groove
description: 织体、律动、乐器配合与编曲段落架构识别库。用于解读钢琴伴奏型、鼓组与贝斯律动、低频掩蔽避让，以及结合 `m2i diff` 拆解“为什么第二遍更好听/副歌如何推爆”。
---

# 织体、律动与编曲架构识别指南

先用 `context` 确认各轨和小节范围。用户只问编曲时保持只读。可用 `focus` 指出对应位置，避免改动仍要用于创作的选区。

## 从段落定位到具体小节

1. 用 `texture --bars 1-32 --json` 找 change_candidates。按相邻小节进退轨数、持续厚度与起音变化排序。候选是听辨位置，独奏休止、过门或鼓花也会引起变化，结合前后若干小节、重复动机、和声与用户标注确认段落。不要仅凭密度命名副歌。
2. 已知两段范围用 `diff --a 5-12 --b 21-28 --texture --json`。对齐相对小节，比较哪条轨在哪一小节加入、退出或延续。默认排除静音轨。轨号查 texture 各段的 tracks。同名乐器仍按轨号区分。概要的密度会过滤疑似转谱伪音，逐小节统计保留实际音符。
3. 分开说明“动得更快”和“铺得更满”。onsets 含鼓与和弦中每个音，drum_hits 是鼓件起音数。mean_voices 为非鼓音符在小节内的键长之和除以小节时长，跨小节的长音也计入，不展开踏板。register 为非鼓最低与最高 MIDI 音高。mean_velocity 是起音力度，不等于响度。拍号变化时注意每小节长度。
4. doubling_candidates 按近同时起音的同音或八度轨对统计。用 `inspect --bars 具体小节 --view vertical` 确认多个拍位是否持续同向，排除偶然共享和弦音及串音。再结合 `harmony`、`motifs` 和同轨的前后材料。鼓和贝斯配合用 m2i-dynamics-restoration 复核。
5. 先给出最能解释听感的一两处小节证据，再说明编曲推断和可借鉴手法。需要仿写才转 m2i-idea-variation。织体术语可查 [reference.md](reference.md)。
