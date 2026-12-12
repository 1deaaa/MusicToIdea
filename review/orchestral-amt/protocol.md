研究范围：针对交响音频转 MIDI 的瓶颈与可复现实验，纳入可核验的多乐器转录、管弦分离、打击乐与轻量重打分工作，优先公开代码、权重或数据。排除纯生成、单一营销分数及无法核验来源。用户已授权调研一切手段。

## 检索记录（2026-12-12）

这是面向工程决策的定向证据综述。以本机复跑为主要证据，文献用来解释局限和确定实验设计。检索范围包含近期预印本与能下载权重的项目，项目作者自报分数和本机数据分开处理。

- arXiv 题名检索 `ti:"multi-instrument music transcription" OR ti:"orchestral music transcription" OR ti:"MuScriptor"`，3 篇。
- 从论文引用、相关项目和网页检索补入 9 篇，arXiv 按编号检索 `2609.33265,2409.10995,2511.21247,2601.09520,2608.01093,2606.11903,2509.12712,2302.00286,2610.11197`，9 篇。
- 检索脚本在 Windows 上使用临时副本适配文件锁和 HTTPS。去重后 12 篇均取到全文，逐篇查看方法、结论或局限等相关部分。全文缓存放在本机 `output/交响诊断/papers`，不放进源代码目录。每篇的适用范围见 [检索记录](corpus.json)。
- OpenAlex 的题名复核通过 4 篇，另外 8 篇中 7 次遇到 HTTP 429。用 arXiv 官方接口按编号重新拉取全部 12 篇，与记录逐项核对版本号和标题，12 项一致。部分文献为预印本。
- 另查项目主页、模型卡及 PyPI，核查权重、支持的输入和实际评测流程。网页检索不提供稳定总命中数。主要检索式如下。

```text
MuScriptor 2026 music transcription orchestral multi instrument model github evaluation separation conditioning
2026 automatic music transcription multi instrument orchestra challenge arxiv new models october YourMT3 orchestral instrument recognition
orchestral source separation 2026 Open dataset SynthSOD EnsembleSet Wind separation arxiv
2026 arxiv automatic drum transcription lightweight SOTA ADTOF ADT Drum-Scribe github
2026 orchestral music transcription arxiv multi pitch instrument note separation joint orchestra dataset piano roll
site:arxiv.org 2026 orchestral source separation woodwinds challenge results 2025 wind open models
music transcription automatic post processing note refinement false positives lightweight model arxiv multi pitch instrument
2026 orchestra automatic music transcription BSED audio labs github orchestral evaluation benchmark unison note F1
site:github.com 2026 automatic drum transcription ADTOF OaF DRUMS transcription model pretrained Beat This Drum Transcription ADT CNN
site:github.com music transcription multi-instrument note-level contrastive clustering model 2509.12712 basic pitch
site:github.com orchestral source separation woodwinds brass SynthSOD model pretrained open 2026
```
