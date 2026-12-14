# 默认高质量路线复核 · 2026-12-15

以 e5e12c3 和当时工作区为起点，功能提交 6d91aee。硬件、解码、节拍、基线见[首轮记录](README.md)，榜单和版本差异见[调研](research.md)。本轮将 01877 和 01878 转为开发曲。以下留出集未用来选拨弦和踩镲规则。人声残余修补在看到失败后增加，单独复核。

## 交付决策

- 独立人声分离优先 SubRoformer Base。自动扒谱在已安装 Leap Xe 时优先沿用。只有 SubRoformer 时可直接运行，用户在下载馆指定的已就绪型号优先于两者。推理前校验 SHA-256，失败时有可用 Leap 才回退并记日志。取消不触发回退。单窗口 2 秒，CUDA 支持时用 BF16，其他情况 FP32。SW 继续读原声，独立分离仍可手动串联。
- 先看收益是否减少实际漏击或音尾错误。拨弦和鼓组以目标分项至少提高 3 个 F1 点、全谱同族起音不下降作为本次工程判断。分离单独考虑逐曲方向、音量、部署成本和下游一致性。小样只作筛选，四首没有支撑总体显著性检验的统计功效。
- 吉他和贝斯沿用 MuScriptor 的声部与起音。归轨后、估计力度前使用 Dettato Notes 校准，保留同音重拨与跨轨同度。限支持 BF16 的 CUDA 设备且 Notes 已安装，其他设备保留原算法。置信度至少 0.5，同音高起音差约 50 ms 内一对一，改动不足 25 ms 跳过，最短 40 ms，音尾不越下次同键。踏板、弯音、静音轨跳过。独立检测每个有效分轨多一次推理。逐音时值未另写入管弦归属记录，保留旧谱对照。
- 鼓组复用已经加载的 Dettato Drums。ADTOF 保留底鼓、军鼓等，细分重复踩镲，补入不与已有镲片冲突的击打。管弦路由不应用此规则。钢琴保持 Transkun V2 与原踏板选项。合唱仅在 GAME 少于两个音且有同步原声时核验新增音的前 100 ms，排除低于同期原声 40 dB 的起音，不删 GAME 原有音符。

## 分离与下游

[44 段逐曲表](voice.csv)。沿用首轮 MUSDB18 预览解码、两端补零及等权逐曲能量比，留出压缩包测试目录第 7–50 段。起始 6 段的人声均值为 Leap 11.499、Base 11.736、官方默认感知微调 11.570 dB。按同一指标选 Base 扩测。上游使用过 MUSDB18-HQ，留出限于本地实验划分。

| 项目 | 原路线 | SubRoformer | 差值 | 提升段数 |
|---|---:|---:|---:|---:|
| 人声 | 10.792 | 12.003 | +1.210 | 39/44 |
| 伴奏对三条干轨之和 | 14.671 | 16.600 | +1.929 | 40/44 |
| 逐段匹配最佳增益后人声 | 11.681 | 12.053 | +0.373 | — |
| 逐段匹配最佳增益后伴奏 | 16.380 | 16.644 | +0.263 | — |

同段配对重采样 10000 次，种子 1215。原始输出差值的 95% 百分位区间分别为 [0.75, 1.75] 和 [1.44, 2.47] dB。若给 Leap 也用原声减人声，伴奏得 15.579。可见增益和残差处理贡献明显。最差一段 SDRNR 人声退 2.66 dB。两模型等权人声平均提高 1.032 dB，42 段改善，额外成本不划算。

含静音共 387.35 秒音频，Leap 子进程 92.22 秒，SubRoformer 官方加载 1.11 秒、四轨推理及读写 68.30 秒，PyTorch 分配峰值 1.06 GiB。内置实现和官方实现六段人声最大绝对差 0，原曲重建最大差 2.98e-8。SW 与 Base 等权鼓提升 0.548 dB，单换鼓 +0.063、贝斯 −0.990、Other −0.318。暂不加第二条重型推理。

对真值分轨、旧分离、新分离和等权音频各用同一转录器，计算与真值分轨转录的起音一致性。旧、单换、等权的人声为 77.91、76.72、77.59，鼓为 85.59、85.67、86.57。此处缺人工歌声谱，无法推断真实歌声准确率。

## 整谱与失败例

[逐曲与分项](quality.csv)。同机四首 Slakh 留出曲固定 45–105 秒。限于变速筛选子集，合成混音。按 ±50 ms 同音高一对一最大匹配，乐器族按 GM 编号整除 8，鼓为独立族且要求同键。严格音尾容差为 50 ms 与参考时值 20% 中较大者。以下是汇总匹配数的微平均，单列有调轨与鼓。首轮整曲表只计有调轨。鼓件以起音为主，合成谱鼓音长会影响严格指标。

| 项目 | 基线 | 默认改进 | 变化 |
|---|---:|---:|---:|
| 全谱同族起音 | 49.00 | 51.29 | +2.29 |
| 全谱同族及音尾 | 17.79 | 20.13 | +2.34 |
| 有调同族起音 | 38.70 | 38.70 | 0 |
| 有调同族及音尾 | 16.87 | 20.70 | +3.83 |
| 吉他贝斯同族及音尾 | 18.47 | 26.58 | +8.11 |
| 全鼓组起音 | 70.60 | 76.07 | +5.47 |
| 踩镲起音 | 81.37 | 90.90 | +9.53 |
| 钢琴起音 | 63.39 | 63.39 | 0 |

5097 个参考事件，预测 4078 → 4270。同族起音命中 2248 → 2402，多报 1830 → 1868。增加 154 次正确击打和 38 个额外误报。拨弦严格命中 271 → 390，起音命中仍为 567。提升集中在 01940，严格命中多 94 个。01917 同族起音 38.03 → 46.76，严格全谱从 9.86 降至 9.11，因新增鼓击均未满足该曲参考鼓时值。01968 鼓已达 99.50，但拨弦起音只有 19.49。尚有归属、起音、力度瓶颈。四段耗时合计 325.11 → 318.61 秒，同期有其他实验负载，不宣称提速。主进程分配峰值约 6.12 GiB，未计子进程和 ONNX。

强制 SubRoformer 的早期版本（after）有调同族起音跌至 36.62，01968 无主唱却补出 335 音。后续残余防护使用过此反例，不计为独立提升。历史人声谱极端检查中，对所有音执行门限，《雨爱》《夕日坂》《雑踏、僕らの街》《枫丹》《原神 META 决战》分别通过 410/410、598/598、665/665、88/88、570/570，《至冬》104/108。实际只筛新增候选，弱合唱仍有漏音风险。

[管弦负例](orchestral.csv)。[SynthSOD 预训练模型](https://github.com/repertorium/SynthSOD-Baseline/releases/tag/pretrained-models) 的 X-UMX 以弦、木管、铜管估计替换细拆掩码，在同一 Other 上投影，50–80 秒提取、中间 28 秒按成品 MIDI 对齐。合谱后三条轨持续音高 F1 在《枫丹》53.88 → 43.17，《至冬》43.41 → 46.88。后者弦乐同音色 39.58 → 37.52，管乐均为零。停止替换。改编总谱有编制差异，不能等同录音分轨真值。

## 许可和分发

[SubRoformer 代码](https://github.com/ArchiMickey/SubRoformer)与[官方权重](https://huggingface.co/archimickey/SubRoformer)明确 MIT，保留版权及许可文本。模型卡另列训练数据条件。[Dettato](https://github.com/kobimusic/dettato) 及 [Notes](https://huggingface.co/kobimusic/dettato)、[Drums](https://huggingface.co/kobimusic/dettato-drums)、[Evidence](https://huggingface.co/kobimusic/dettato-evidence)、[Grouper](https://huggingface.co/kobimusic/dettato-grouper) 按 Apache-2.0 管理。项目可保留 AGPLv3 方向，第三方材料保留原许可，发行包需附许可和适用的 NOTICE。此次未打包任何权重。旧 SW-Fixed、Leap 镜像授权及其他非商业条款仍需逐项核对。测试音频与成品 MIDI 仅本机使用。

## 试听

本机 output/bench1215/challenge 下，typical.wav 和 loss.wav 按原声、Leap、Base、参考人声排列，每段约 6.8 秒，间隔 0.5 秒。Track01940-AB.wav、Track01917-AB.wav 和 Track01968-AB.wav 取原曲第 57 秒起，0、13、26 秒分别进入原声、旧谱、新谱。用同一 GeneralUser-GS、等均方根渲染。试听供人工复核，未做盲听偏好统计。


## 整曲与路线消融

开发曲 01877，250.8 秒，使用 CLI 的 auto 和 keep-stems，输出 7 条音频、6 个分谱和 1 个总谱。整曲按首轮口径统计，有调起音 57.70 → 57.70，同族起音 39.81 → 39.81，加音尾 6.58 → 19.00，力度绝对误差 23.4 → 23.1。鼓组起音 48.11 → 56.95。耗时 210.61 → 239.78 秒。full-AB.wav 从第 100 秒开始，顺序同上。旧测试的另一首整曲 01878 只做了分轨消融。

冻结分轨单独评估，依次为原算法、复用原曲 Notes、分轨 Notes，计同族且要求音尾。

| 曲目 | 吉他 | 贝斯 | 鼓起音，旧 / Dettato 单模 / 新联合 |
|---|---|---|---|
| 01877 | 4.68 / 19.14 / 26.52 | 19.41 / 47.50 / 53.15 | 48.49 / 44.94 / 57.40 |
| 01878 | 15.76 / 21.02 / 27.67 | 26.99 / 35.58 / 39.67 | 30.59 / 32.50 / 40.03 |

01877 直接把 Dettato 独立检测全写成吉他能达到 48.92，但会失去 MuScriptor 的多把吉他与音色分组，尚未解决归属问题。钢琴分轨直接替换也没有保留原踏板语义。

GPU 复核 SubRoformer 的四个人声反例，按 01916、01917、01940、01968 排序，合唱处理后音数从 85、0、54、335 变为 0、0、1、0。默认 Leap 分轨复跑同样的门限，四段仍为 0、3、0、0。历史两首交响分轨上 GAME 输出 31 和 58 个音，仍允许合唱复核至 86 和 106 个音。这里记录合唱阶段事件数，不代表逐音人工准确率。

## 复跑补充

先按[首轮命令](README.md)在独立目录准备混音、模型、校验数据和合成音源。请在全新实验副本运行，避免往旧记录中追加或覆盖。实验脚本使用相对路径，工作目录为仓库根。脚本以函数替换隔离旧行为。before 禁用新增的拨弦、鼓件和残余过滤，使用 Leap。after 强制使用 Base 并保留旧合唱行为。default 使用双模型已安装且无显式偏好时的自动路由，保留本次同组测试时的合唱行为。guarded 强制使用 Base 并启用残余过滤。默认与 Base 的残余复核可直接复用音频缓存。此前的自动原始计时在应用算法改动前取得。

```powershell
$py = (Resolve-Path .runtime/python/python.exe).Path
$b = 'output/bench1215/challenge'
New-Item -ItemType Directory -Force $b
.\m2i.bat download-model subroformer_base
& $py -m review.bench1215.fetch_challenge sub
uv pip install --target "$b/lib" --python $py omegaconf==2.3.0
$env:PYTHONPATH="$b/SubRoformer-main;$b/lib"
& $py -m review.bench1215.sub_test mus
& $py -c "from review.bench1215.separate import prepare,separate;from review.bench1215.sub_test import predict,base;p=base/'hold';prepare(p,slice(6,None));separate(p,('leap','direct'));predict('base',['hold'])"
& $py -m review.bench1215.sub_score
& $py -m review.bench1215.vocal_report
& $py -m review.bench1215.parity
& $py -m review.bench1215.stem_midi
& $py -m review.bench1215.note_probe
& $py -m review.bench1215.tails
& $py -m review.bench1215.kit
& $py -c "from review.bench1215.kit import compare;compare()"
foreach ($m in 'before','after','default') {
    & $py -u -m review.bench1215.paired $m *> "$b/$m.log"
}
& $py -m review.bench1215.report_quality
& $py -m review.bench1215.choir_guard --default
& $py -m review.bench1215.choir_guard
& $py -m review.bench1215.guard_archive
& $py -m core.m2i transcribe output/bench1215/test/Track01877/mix.flac --engine auto --out "$b/full01877" --keep-stems --json
& $py -c "from review.bench1215.score import report,root;print(report('Track01877','full',next((root/'challenge/full01877').rglob('*Full_Score*.mid'))))"
$env:PYTHONPATH='output/bench1215/lib'
& $py -m review.bench1215.reels
```

交响挑战需要本机同名录音、交响复核目录中原有细分轨和用户下载目录的成品谱。上游 [X-UMX](https://github.com/asteroid-team/asteroid/blob/master/asteroid/models/x_umx.py) 源码校验不符时终止，不自行放宽散列检查。

```powershell
& $py -m review.bench1215.fetch_challenge sod
$env:PYTHONPATH=$b
& $py -c "from review.bench1215.orchestra_challenge import prepare,compare;prepare();compare()"
```
