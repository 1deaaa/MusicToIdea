# SubRoformer 推理子集

来源为 [ArchiMickey/SubRoformer](https://github.com/ArchiMickey/SubRoformer/tree/adb2424e99b00393602f365a22a3ed831fc276fe/subroformer)。保留上游 MIT 许可。仅引入模型和子带分析所需的 dsp、dsp3 文件，保留原文便于跟踪上游。dsp3/utils.py 固定走上游 PyTorch 参考实现，移除 Triton 分派。base.json 取自 sbroformer_base_4stem.yaml 的模型字段，指定 dsp3 后端。

权重由下载馆按固定修订与 SHA-256 独立下载。[官方模型卡](https://huggingface.co/archimickey/SubRoformer) 另有训练数据说明。切换版本时同步检查配置、采样率、输出顺序、窗口、散列和许可，用 review/bench1215/parity.py 和官方推理做逐采样复核。项目封装位于 core/subroformer.py。
