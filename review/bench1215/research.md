# 2026-12-15 公开方案复查

本轮从提交详情、上游发布物和模型卡重新取数。记录在[逐项核验表](entries.csv)，每行含原链接与提交条件，脚本 [entries.py](entries.py) 可重新抓取。榜单的总体 SDR 只在同一数据集同一列横比。相同测试集不保证相同输入编码、计算量、模型训练集或调参历史。未向平台提交本地音频。

## 人声与伴奏

[Leap Xe #10846](https://mvsep.com/quality_checker/entry/10846) 使用人声权重、FP32、重叠 2、批量 2、不做增广，伴奏由混音减人声得到。下列 Multisong 数字顺序为人声 / 伴奏，单位 dB。本机自动档为重叠 4、混合精度，另行测试。

| 提交 | 人声 / 伴奏 | 比 Leap 人声高 | 可复现性判断 |
|---|---|---:|---|
| #10846 | 11.7920 / 18.0995 | — | [权重来源](https://huggingface.co/pcunwa/BS-Roformer-Leap)，本地有对应文件 |
| #11330 | 12.4823 / 18.7900 | 0.6903 | 平台列出 124 bands 和 SubRoformer，缺精确权重配对与融合参数 |
| #10197 | 12.3339 / 18.6414 | 0.5419 | 平台 124 bands。未找到与提交可核对的公开权重哈希 |
| #11329 | 12.2332 / 18.5409 | 0.4412 | 平台 20 秒窗口。[官方仓库](https://github.com/ArchiMickey/SubRoformer)和[模型卡](https://huggingface.co/archimickey/SubRoformer)发布四轨，无法确认是平台二轨版本。官方另用 500 首内部训练录音 |
| #11422 | 12.0463 / 18.3537 | 0.2543 | 八模型及训练的融合器，公开基模型不足以复原融合器 |
| #11136 | 11.9755 / 18.2830 | 0.1835 | [ugamii 七模型](https://github.com/ugamii/ugamii-vocal-ensemble)提供代码、融合权重、离线缓存和校验流程，最接近可重跑。作者说明缓存约 2.33 GiB，MIT 适用于代码与融合权重，各底模单独审查 |
| #11437 | 11.9900 / 18.2974 | 0.1980 | 提交注明实验分支加入 SubRoformer Base。检查时主 README 仍描述七模型 |
| #11465 | 11.9018 / 未报 | 0.1098 | Leap 加 48 kHz Base 的局部电平融合，未给完整参数，不能由人声推填伴奏栏 |

## 多声部

[SW #10847](https://mvsep.com/quality_checker/entry/10847) 为 FP16、重叠 2、无增广，Other 合并钢琴和吉他。以下同序为贝斯 / 鼓 / Other。

- [SC-Former Medium #11473](https://mvsep.com/quality_checker/entry/11473) 为 15.5010 / 14.7440 / 9.1230。贝斯比 SW 的 14.5643 高 0.9367。[ZFTurbo 发布页](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases)核到 Small 四轨。未取得相同 Medium 权重，四轨输出也无法直接支撑钢琴和吉他专轨。
- [Tiramisu #11453](https://mvsep.com/quality_checker/entry/11453) 为 15.2157 / 14.7725 / 9.5219，后两列高过上述 Medium。disband.io #11432 为 14.8046 / 14.3603 / 9.0526，MLSLABS WCJ V2 #10913 为 14.8164 / 14.2893 / 8.8537。这三条未取得可闭合的代码、权重和推理参数。
- [SCNet XL 公开列表](https://github.com/ZFTurbo/Music-Source-Separation-Training/blob/main/docs/pretrained_models.md)与 #8375 贝斯 14.8705、#8376 鼓 14.3505 要区分，后两条各自混合了其他模型。Quatra #10674 为 14.7406 / 14.2026 / 8.8068，含三路及残差。Satolep #11292 → #11293 同为 MLX O4，增加增广后只提升 0.0131 / 0.0216 / 0.0213。本地测了两路变换，保留原有 Other 求和。
- [钢琴](https://mvsep.com/quality_checker/leaderboard/piano) disband.io 7.9321 对 SW #9578 的 7.8031。[吉他](https://mvsep.com/quality_checker/leaderboard/guitar) 9.1555 对 Satolep 增广 9.1224、SW #9245 的 9.0120。专项版本各异。
- [弓弦 #9007](https://mvsep.com/quality_checker/entry/9007) 5.4176 对 Gilliaan V2 #10610 的 4.6863。[管乐 #8933](https://mvsep.com/quality_checker/entry/8933) 9.8225 对 Mega-53 #10701 的 8.6291。两差值分别 0.7313、1.1934。未查到对应平台精确发布链。[主和声 #9570](https://mvsep.com/quality_checker/entry/9570) 为主唱 11.0848、和声 7.1379、和声加伴奏 16.4711，伴奏单列为空，不能换算成 Multisong 人声优势。

## 多轨 MIDI 与专项

[Dettato 作者表](https://github.com/kobimusic/dettato)的九组 59.2 对 45.1 是起音、持续帧、音尾和鼓四项 F1 均值。九组包括 Bach10、Dagstuhl、PHENICX、五组 RWC 和 Slakh。作者明确只评了转录器与鼓，未串联修复和分组。作者在 Mirelo 公布的三组上列 60.8 对 Mirelo A2M v1.1 Pro 56.1、MuScriptor 47.4、YourMT3+ 45.7。数据源及聚合方式受作者报告限制，不能推出本软件与商业方案的差值。

- 分离后，[Transkun](https://github.com/thevoidmain/transkun) 保留踏板或烘焙，GAME 可用 Dettato Notes 复核，鼓由 ADTOF 与 Dettato 结合。吉他、贝斯、管弦等沿用 MuScriptor 分角色转写。合谱还会调用 Notes 复核。新速写复用 Notes 和 Drums，新增 [Evidence](https://huggingface.co/kobimusic/dettato-evidence) 与 [Grouper](https://huggingface.co/kobimusic/dettato-grouper)。[社区 ONNX 导出](https://huggingface.co/fpp-ableton/dettato-onnx)提供四个模块的另一种部署选择，缺本机整链一致性与加速证据。
- [TART](https://arxiv.org/abs/2609.11904) 面向吉他弦品及技法，四组平均音频到 MIDI F50 为 81.35%，不可与本项目 GuitarSet 40 段直接排名。[Basic Pitch](https://github.com/spotify/basic-pitch) 和 [tabgen](https://github.com/aguilasa/tabgen) 可作为贝斯滑音、推弦及指法导出候选。没有带逐音弯音真值的本机对照，速写不会增加弯音和 CC64。
- [GAME](https://github.com/openvpi/GAME) 和 [ROSVOT](https://github.com/RickyL-2000/ROSVOT) 分别保留为当前独唱方案和复杂伴奏下的对照。合唱 GM 音色不等于人声旋律真值。[社区鼓组实验](https://github.com/chanfriendly/drum-trainer/blob/main/scripts/eval/README.md)指出 ADTOF 五类需要区分转录和对齐输入，本次同时检查鼓音高和时间。现有 [Beat This!](https://github.com/CPJKU/beat_this) 的拍点足以定位部分导出漂移，先修网格。[实时版本](https://github.com/CPJKU/beat_this_live)适合流输入，暂缺离线优势。
- [MuScriptor](https://huggingface.co/MuScriptor/muscriptor-large) 和 SW-Fixed、ADTOF 等以项目登记及各自模型卡为准，有非商业限制。Dettato 四个权重按上游 Apache-2.0，新增配置来自相同版本的模型仓库。发行前需要按整个依赖与音源组合复核许可，本文没有商业发行授权结论。

## 从导入到可编辑

[HOT-Step-CPP](https://github.com/scragnog/HOT-Step-CPP) 已有 Dettato、MuScriptor、Beat This! 和识别中预览，等待期间即可检查音符。[TheAgencyMGE/stemforge](https://github.com/TheAgencyMGE/stemforge) 保留原始音符并按音频证据修订。[tsondo/StemForge](https://github.com/tsondo/StemForge) 偏重分轨到合成、混音的串联。中文项目 [music-to-midi](https://github.com/mason369/music-to-midi/releases) 提供多格式谱包与项目状态，[audio2score](https://github.com/LinnnnYue/audio2score) 面向 MuseScore 交接。

[韵律和音符编辑 RipX](https://hitnmix.com/changes/)、[Klangio 格式交付](https://klang.io/help/download-formats/)、[Songscription](https://www.songscription.ai/faq)、[Suno Studio MIDI](https://suno.com/release-notes/studio-improved-midi) 的目标使用环节各异。没有向第三方发送录音，未测其人工修改分钟数。这里用本地处理时间、严格匹配遗漏和多报拆开看。速度门槛设为整曲耗时至少减半且音高起音不退，才值得增加快速入口。替换默认还需不同编制的乐器族、同度齐奏和自然度都守住，不能让用户以更多重配器工作换取速度。
