---
name: m2i-reorchestration
description: 乐队改小编制、弦乐四重奏、管乐、吉他、键盘与民族乐器重配，声部交接、保留原谱续写、按原曲技法发展乐句。
---

# 在原谱上改编或续写

## 先确定交付对象

仅换整轨音色用 [选乐器](../m2i-instrument-choice/SKILL.md)。整首钢琴缩编优先 [钢琴卡](../m2i-piano-reduction/SKILL.md)。重配多个声部、选取一条独立声线或八度配置用 revoice。保留原谱追加音符用 patch。需要新的多轨独立乐句或全新工程才用 compose，给 compose 加 --file 只借用节拍图。

用 context、study --techniques 和 [演奏证据](../m2i-technique-study/SKILL.md) 核对目标轨。先标出不可动的音和时间、不可缺的回应与低音，再区分和声支点、节奏驱动、质感加倍和可舍弃的填充。一个轨不一定只有一个角色。主旋律换轨时先在副本理清交接。用户明确了编制就按其目标做，不要自动套成钢琴加伴奏。

## 编制映射

`revoice --file 原稿.mid --parts 编制.json --json` 默认只看取舍。加 `--out 改编.mid` 另存新文件。实时去掉 --file，加 --preview 比较整谱，采纳会替换全部原轨。只导出数组中的声部，数组顺序是目标轨序。允许同一原轨分给多个目标声部。原曲踏板、弯音和混音不移植。

```json
[
  {"source":1,"name":"主题","program":40},
  {"source":3,"name":"中声","program":41,"part":"inner","mode":"line","range":[53,72],"bars":[5,12]},
  {"source":0,"name":"低声","program":42}
]
```

- source 是原轨号，GM program 从 0 起。默认 mode 为 keep，原样保留所选音，给定 range 时越界拒绝。bars 是首尾均含的起音小节数组，省略取全轨，跨界音尾保留。
- part 默认 all。top、bottom、outer 保留单音，inner 只取内声。整数按同组音高从高到低取第几位，从 1 起，缺音则休止。多条独奏从同一和弦分出时，用不同序号并复核声部交叉与缺席，避免各条都从同一批候选取到相同的音。
- mode 为 line 时每个符合条件的起音组取一个音，可按八度移进 range 指定的实音区间。算法优先减小全句跳进，必要时收短前音。不能用它保护要求逐音不变的旋律。错开起音的和弦先用 study 查跨度，再给 revoice 加合适的 --chord-ms，默认 35 毫秒。鼓轨只支持原样取音。
- 检查 omitted_tracks、omitted、empty_groups、octave_moves、shortened、largest_leap。安排为同一个人的声部还要查横向换位、呼吸和持续负担。声部独立优化不保证合奏可行。按 [乐器表](../m2i-technique-study/instruments.md) 为目标重做发音和释放，不能把键盘的延音踏板直接交给管乐。

内声要托住和弦时，共同音可能很有用。若需要能单独哼出的对答，先看 repeated_steps（相邻同音次数）。只改 mode 为 step 再听一次。它将同音与移动两个半音按相同代价处理，给近距离运动更多机会，也可能产生来回摇摆。两条候选都要查是否漏掉关键和弦音、与主声部撞音或抢词。长休止前后可分句比较，算法没有自动划分乐句。

## 保留现有各轨并续写

先读末句音尾、音高、节拍、CC64、CC11 和弯音末值，留意下个乐句的弱起。用 `patch --file 原稿.mid --patch 追加.json --dry-run --json` 核实，再把 --dry-run 换为 --out 新谱.mid。实时试听改用 --preview-score。示例为第 1 轨在第 13 小节首拍追加一个测试音。

```json
[{"op":"add_notes","track":1,"append_only":true,"notes":[[13,1,67,0.5,78]]}]
```

行顺序为全局小节、拍位、MIDI 音高、四分音符时值和可选力度。append_only 按每条目标轨独立检查，新增音不得早于末音松键。该批只能提交带此标志的 add_notes。多声部可一次提交多条。曲线可能延续到新增音。对原音仍在响时的叠加、插入或替换另行处理，不能擅自取消保护来绕过报错。

## 验收

分开检查用户要改的部分与要保持的部分。用 context 读回输出轨序、音色、音数，inspect 核对保护声部，study 查看接缝、音区和必要的重叠。先听声部独奏，再听与低音、节奏组的关系，最后比较合奏的主次、密度与音色遮蔽。控制器、移调记谱与音源细节另查。长段参考 [主题发展与局部返修](../m2i-long-form/SKILL.md)。
