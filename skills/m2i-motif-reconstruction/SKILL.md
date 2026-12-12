---
name: m2i-motif-reconstruction
description: 重复乐句与移调对照。适用于重复段少音、对照主歌、复用乐句。
---

# 重复乐句与移调对照

1. 用 `motifs --track 0` 找一小节节奏近似的候选。matches 每项依次是参考小节、从参考到当前的半音偏移、不一致的音符下标（从零起）。音符数量不同或自由速度会漏检。
2. 用 `diff --a 1-4 --b 9-12 --notes --json` 对照前后句，检查各声部进退、移调、节奏置换与结尾变化。逐音差异按近似拍位分组，多声部要看纵向视图。
3. 用户要求复制时先检查目标空位，再用 `copy_phrase` 指定 track、bars、to_track、destination 和整数 semitones。它会叠加音符，按四分音符长度适配变速，不复制踏板。创作性改写用 propose-track --preview。

命令由根目录 `.\m2i.bat` 执行。遵循工作流总纲，分析请求只读。修改先 `patch --patch 文件 --dry-run --json` 核对范围，再用同一补丁执行并读回。
