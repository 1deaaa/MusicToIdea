# 联合转谱漏音实验

这里单独训练候选音判别器。它不改变默认转谱，也不下载训练数据。使用有权用于训练的同录音音频和参考谱，按作品拆分数据，保留未参与选模型的测试集。不能把同一作品的其他切片、移调或换音源版本分到测试集。

## 准备输入

每段先运行联合转谱并保留原始候选。原混音和四条分轨应当同时开始，推荐取 30 秒片段。用 `scripts.note_recovery.features.build_example` 创建一个片段的 NPZ。

```python
import numpy as np
from scripts.note_recovery.features import build_example

# base 为联合转谱导出的发声轨，guide 为整段速写。均排除鼓和默认静音轨。
# base、guide、ref 的每行按起音秒、MIDI 音高、结束秒、从零起的 GM、轨道号排列。
# mix 为混音起音候选，按起音秒、MIDI 音高、结束秒、置信度排列。
sources = {name: f"{name}.wav" for name in ("mix", "piano", "guitar", "bass", "other")}
sample = build_example(base, guide, mix, ref, sources)
np.savez("song01-a.npz", **sample)
```

保持各组输入按时间升序。参考谱只用于训练标签及计分。先按同音高、同一 GM 族、起音差不超过 50 毫秒一对一匹配已有音，剩余参考音才可标记候选。按同一协议重新匹配补音前后两版来计算 F1。

## 训练和检查

准备 JSON 数组，每段一行。文件路径相对清单，`group` 使用稳定的作品 ID。脚本检查作品组和输入路径是否重复，无法自动识别被另存改名的同一首曲子。两个集合各需覆盖正负例。

```json
[
  {"file": "song01-a.npz", "group": "song01", "split": "train"},
  {"file": "song02-a.npz", "group": "song02", "split": "test"}
]
```

在项目根目录执行，最后一个参数指定尚未创建的本地目录。需要 Python 3.11、NumPy、SciPy、SoundFile、PyTorch 和 scikit-learn。

```powershell
& .\.runtime\python\python.exe -m scripts.note_recovery.train output\manifest.json output\note-models
```

- `notes` 对照使用 50 维音符、上下文和混音检测特征，包含检测器置信度。三个随机种子各训练 16 轮。
- `joint` 在同样的输入上增加混音、钢琴、吉他、贝斯和其他伴奏的谐波。每路取六个时间窗，编码基频、泛音、邻频和电平。直接特征训练 16 轮，相对其他乐器的特征训练 10 轮，两个分支各三次取均值。因此两版计算量不同。
- AP 衡量全部候选按分数排序的表现。实际试补只处理已有声部的吉他或铜管，门槛为 0.8，排除同键重叠和其他轨的同音起奏。双侧约束另要求之前和之后 0.05–0.6 秒均有同族起音。
- 以候选集为单位保存检查点，权重仅供离线研究。脚本汇报起音 F1、命中增量和逐片段胜负。切换、齐奏和回放需要另行检查，详见[评测记录](../../docs/benchmark.md)。
