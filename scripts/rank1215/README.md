# 2026-12-15 分项挑战复跑

[总表与取舍](../../docs/benchmark.md) · [榜单快照摘录](results/ranks.csv) · [逐曲数字](results/)

## 在本机复查

本轮 Windows、RTX 4070 Ti SUPER 16 GiB、便携 Python 3.11.15。自动推荐与最高预设在此机相同，采用 BF16、重叠 4、原生段长、MuScriptor Large。平台 SW 10847 为 FP16、重叠 2。时间和显存是运行参考，受缓存及其他进程影响。全部 MIDI、个人录音和候选权重留在本地。

复用[既有基线](../../review/bench1215/README.md)和[挑战集](../../review/bench1215/quality.md)的 output/bench1215。需要同一批 Slakh 的 test、blind-test、tempo-test，challenge/default 逐轨 MIDI 与音频、两首整曲 auto/mix、MUSDB separation 和 challenge 下 hold、base、perceptual 等缓存。实验助手依赖 review/bench1215 中的评分与试听函数。只有结果表时可直接按下文公式复算。跑推理请在独立工作副本操作，保留旧结果，使用尚不存在的 output/rank1215。各实验可以按需单跑。

```powershell
$py = (Resolve-Path .runtime/python/python.exe).Path
$env:PYTHONPATH = (Get-Location).Path
New-Item -ItemType Directory output/rank1215 -ErrorAction Stop
& $py -m scripts.rank1215.boards
& $py -m scripts.rank1215.keys
& $py -m scripts.rank1215.validate_keys
& $py -m scripts.rank1215.gate
& $py -m scripts.rank1215.merge
& $py -m scripts.rank1215.audio
& $py -m core.m2i review --file output/rank1215/merge/Track01917-after.mid --kind held --limit 2
& $py -m scripts.rank1215.drumcheck
```

boards 缓存当日页面，在线榜单会更新，结果目录只保留前三和涉及的提交。Multisong 得分依次为贝斯、鼓、其他、人声、伴奏。keys 诊断来源，validate_keys 另跑四首的两轨转谱，gate 记录两轨结果 protected.csv。merge 在复核入口截取同一份谱，前后回读，断言减少音数等于暂存条数。按选定行汇总，F1 百分数为 200 × 总命中 /（总参考 + 总预测）。完整合谱以 merge.csv 为准，其他乐器也能保护同度音。audio 与 family 复用 output/bench1215/lib 的 tinysoundfont 0.3.7 和同一音源，逐段均方根响度对齐，12 秒一段，间隔 1 秒。属于人工试听材料，未做听众盲测。

## 独立模型对照

以下目录均相对 output/rank1215。先比对下载文件 SHA-256，保留原 models。官方包可用性、许可应按具体文件复查。

| 试验 | 下载与位置 | SHA-256 |
|---|---|---|
| SCNet XL | [源码](https://github.com/ZFTurbo/Music-Source-Separation-Training/tree/629c103b1344de50521bf86881f96a1a1ee14098/models/scnet) 置于 Music-Source-Separation-Training-main/models/scnet。[v1.0.15](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.15) 的 model_scnet_ep_36_sdr_10.0891.ckpt 和 config_musdb18_scnet_xl_more_wide_v5.yaml 分别命名为 xl.ckpt、xl.yaml | ac25975f0f5704f3d1a3c3c251505b7a0f417a22eafe82773440ee4f7e14b74f |
| MD Beat This | [源码](https://github.com/fosfrancesco/md_beat_this/tree/ab0011254b12c5fcaa4ae157506e912ddf41b257) 置于 md_beat_this-main，[run1.ckpt](https://github.com/fosfrancesco/md_beat_this/releases/download/v1.0/run1.ckpt) 在实验根目录 | 970d40b0b1f834029684c9c19609fa405d1dbb1daabf973d3c4d894776dfd3f0 |
| [Transkun](https://github.com/Yujia-Yan/Transkun#model-cards) | [checkpointMSimpler](https://drive.google.com/file/d/1pxGpO8eCdFxMRrXi_YUh7_uC0Ae26coB/view) 下放 model.conf 和 checkpoint.pt | 76469be487911e110e0e661fadb583645e89c35364faa1ef8897d5600ba6ce20 |
| Transkun 增广 | [checkpointMSimplerAug](https://drive.google.com/file/d/1Hg5ua8vYdtg1Y-MnXD0mLyhRK9Srd7hm/view) 同上 | 8bd6b4b5ddf9ce8c5f296a57859eec9f166cd337c35245ec2a2576d90be68c4c |

```powershell
& $py -m scripts.rank1215.challenge mus
& $py -m scripts.rank1215.challenge hold
& $py -m scripts.rank1215.piano
& $py -m scripts.rank1215.beats
& $py -m scripts.rank1215.get_orchestra
& $py -m scripts.rank1215.orchestra bowed_strings
& $py -c "from pathlib import Path; from review.bench1215.orchestra_challenge import compare; compare(Path('output/rank1215'), ('control','split','bowed'))"
& $py -m scripts.rank1215.family
```

- **四轨替换**　MUSDB 预览 6 段初筛、44 段留出。逐段计算 10 log10（信号能量 / 误差能量）再等权平均，跳过参考均方不超过 1e-7 的静音。Other 合并钢琴和吉他。SW / XL / SW 与 XL 等权的贝斯为 9.193 / 8.279 / 9.298 dB，XL 在约 387 秒音频上花 60.08 秒、峰值 1.323 GiB。SW 与 Base 等权让 Other 从 7.086 到 7.434，鼓从 11.248 到 11.796，鼓 34/44 段提高。另测 Slakh 鼓谱，命中从 1200 到 1205，01916 少中 2 个。现有方案无需多加载模型。这里的等权平均和平台 8375 的配方有区别。
- **推理增广**　贝斯 WCJ V2 10913 第 5、disband.io 11432 第 6、Quatra 10674 第 9、Satolep 11293 第 10。后两者走 MLX，平台 Satolep 11292 到 11293 只提升 0.0131 / 0.0216 / 0.0213 dB。[前轮两路变换](../../review/bench1215/research.md)收益不稳定。本轮优先跑跨模型替换，未在 Windows 复现各家 MLX 实现或 WCJ V2 服务。
- **钢琴与节拍**　钢琴使用固定 SW 分离轨，项目相同踏板处理。01940 比赛版多输出 155 音且少命中 1 音。节拍按 01916、01917、01940、01968 完整录音逐首等权，导出 MIDI 后重读，拍点 70 ms。Beat This 与 MD 平均推理 0.414 / 5.098 秒，峰值 0.296 / 0.443 GiB。MD 的小节优势未稳定传递到导出谱，且有非商用限制。
- **管弦**　get_orchestra 固定 [Mega-53 仓库版本](https://huggingface.co/noblebarkrr/BS-Roformer-MVSep-Mega-53-stems/tree/0677941f9cdfd891a6bc3336229244e197035327)，核对大小与 LFS 指纹。需要 output 下《枫丹》《至冬》原始 FLAC、交响复核的同名伴奏、challenge 下对应 current 三轨、用户 Downloads 下两份同名交响乐-成品.mid。取伴奏 40–90 秒的中间 30 秒，固定原 Other 总和，按相同 Wiener 投影回分，重建最大绝对采样误差不超过 5.96e-8。与成品改编谱对齐后评中间 28 秒。改编谱与录音的音色选择可能有差别。
- **失败案例**　[枫丹](../../output/rank1215/枫丹/对照.wav)和[至冬](../../output/rank1215/至冬/对照.wav) 在 0、13、26、39 秒依次为原声、现有三轨、铜木管分别提取再合并、替换 Mega 弓弦。合谱后持续音高 F1 依次为枫丹 53.88 / 51.23 / 53.19，至冬 44.17 / 43.58 / 40.56。拆铜木管后枫丹弦乐同音色 F1 掉到 0，仍有 197 音，弦群被判成大提琴和低音提琴。合并同族后为 45.11，对照 44.85。至冬原方案管乐同音色为 0，同族 46.50。后续应优先验证具体乐器归属，单看音高会漏掉这类错误。
