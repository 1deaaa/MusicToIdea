---
name: m2i-acoustic-ears-audit
description: 对照原声核查转谱和起音，区分纯符号分析、分轨与混音证据。
---

# 声学审计

先确认检查的是主谱、候选单轨还是另存的合奏版本。音频对齐分数衡量转谱还原程度，无法评价原创旋律。未实际试听时说明证据来源。

### 第 1 层：原声 vs MIDI 确定性声学对照（`m2i audit`）
省略 --audio 会自动找关联原声。核对 JSON 返回的 mode、audio_source 和 audio_path。显式路径不存在时先解决文件问题。
```bash
# 自动探测当前工程关联原声，对指定区间做 5 维声学对照
.\m2i.bat audit --bars 1-16
# 或显式对照某一条独立分轨（最精准！）
.\m2i.bat audit --track Piano --audio "output/歌曲名/歌曲名_(Piano).wav" --scope matched_stem
```
对照结果有五个维度：
1. **和声色度相似度（CQT Chroma）** + 逐小节「原声有但 MIDI 漏的音级」与「MIDI 有但原声弱的音级」；
2. **瞬态起音对齐（项目自定义 ±55ms）**：Precision、Recall、F1 与带正负号的中位时间偏移（ms）；
3. **动态能量包络相关度（RMS vs MIDI 能量）** + 精准抓出 `midi_dropout`（原声响但 MIDI 空白）与 `silent_audio_bleed`（原声静音但 MIDI 乱响）；
4. **四频段能量分布对照（Low / LowMid / Mid / High）**；
5. **Plomp-Levelt 心理声学粗糙度（Roughness）**。

### 第 2 层：纯符号心理声学与工程体检（`m2i lint` + 无原声 `m2i audit`）
原创、换编制与变奏允许直接试听。需要筛查谱面时用 lint 看参考音域、跨轨二度、力度分布或踏板。怀疑局部音响过密时可用 `audit --no-audio` 看符号粗糙度。两者都不衡量创作水平。参见 [按需复核](../m2i-workspace-workflow/musical-review.md)。

### 第 3 层 按疑点试听

先给出一两个值得听的位置和可辨别的假设。原声存在且已对齐时，可以用 focus 定位，再对比 MIDI、原声以及合奏。没有对应音频时只说明符号证据。

## 二、声学指标能支持哪些推断

### 1. 和声色度

读取 worst_bars 的实际 grade 和 flags。评级同时考虑起音和漏空等信号，不能仅用色度推算。chroma_similarity 高说明音级分布接近，不保证八度、声部归属或和弦解释正确。低时先查原声是否匹配、时间轴是否对齐，再查 audio_only_pcs 和 midi_only_pcs，复核具体起音。

### 2. 起音

precision 低先查多检、演奏装饰与检测器漏检，recall 低先查分轨范围、遮蔽和漏音。两者都低时对照 grid 的分段偏移。median_timing_offset_ms 只统计匹配到的起音，同时核对 onset_matched_count。不要因单个统计量批量量化或删除音符。

### 3. 动态

energy_correlation 反映相对起伏，受混音响度、乐器密度、奏法和音源影响。先看 dropout_bars 和 bleed_bars，核对重合时间与鼓组，再决定是否调整力度。

### 4. 四频段能量对照 (`spectral_bands`)
- **音频 `Low(<180Hz)` 占比远高于 MIDI（例如 35% vs 4%）**：先排除底鼓、音源和混音差异，再核对低音是否漏扒或错八度。此时 `m2i harmony` 判出的转位低音可能不可靠。
- **MIDI `High(2k+)` 占比异常虚高**：警惕泛音八度串音污染。

### 5. 心理声学粗糙度 (`roughness`, Plomp-Levelt 近似)
只比较相近音区、力度和编制。算法以半拍采样、选最强八音、用有限泛音近似，小节平均会淡化短促碰撞。查具体音的重叠、解决和配器，再决定是否调整。

---

## 三、严防机械误判的 3 个声学常识例外

1. **单轨 MIDI 对照整曲混音（`single_track_vs_full_mix`）**：拿单独一条钢琴 MIDI 去对比含人声+鼓+贝斯的整曲音频时，`Recall`、低频占比和能量相关度天然会偏低（因为鼓和贝斯本就不在钢琴轨里）。此时重点看 **Precision** 和 **MIDI 音符是否都落在原曲真实色度上**；若工作区里有分轨音频（如 `*(Piano).wav`），优先改用 `--audio` 指定同轨分轨！
2. **鼓组轨（`is_drum=True`）**：打击乐无固定音高，不要看 Chroma，只看 `Onset F1` 与 `Energy Correlation`。
3. **重失真吉他 / 浓重混响弦乐与人声**：失真泛音和长混响尾音会让原声 CQT 色度变糊，此时 `Chroma 0.62–0.72` 已经属于相当不错的水准，不要误判为“严重跑调”。

---

## 四、两大高频场景标准动作

### 场景 A 转谱准确度

按任务选择整谱或相应分轨。只有实际传入同时间轴的对应分轨时才用 --scope matched_stem。用 audit 与 lint 定位，再检验用户关心的旋律、低音或节奏。整体评分不能背书局部音符。

### 场景 B：生成 AI 灵感变奏草稿后的「盲写自检（Diagnose, Then Refine）」
1. 主谱、候选、实际替换后的乐谱分别判断。`propose-track --lint` 的 lint_scope 说明本次检查范围。未选检查时为 null。草稿未采纳前，直接跑 audit 或 lint 查到的是主谱，`draft 编号 --lint` 可单查已编辑的候选。
2. 对另存的目标谱用 `lint --file 文件.mid`、`audit --file 文件.mid --no-audio`。lint_scope 的 standalone 表示仅草稿，overlay 表示叠加，replace_selection 表示按当前选区首音模拟替换。带表情的替换候选仅查单轨，需另听控制器和合奏。等力度、低音冲突是复核线索，保留有意的固定力度和张力。

## 修谱时的证据边界

色度会折叠八度，能量相关性受鼓件与音源响度影响，起音匹配也无法确认声部归属。审计结果用于定位。逐音修改前用 `inspect --include-artifacts --json` 核对起止、实际音高和有效踏板音长，按 `m2i-score-restoration` 的校验键预演。将混音与分轨分别核对，记录改善和退步的指标。原声与 MIDI 不是同一时间轴时先对齐，不把整体偏移解释成演奏错误。
