# SwiftF0 音高检测

取自 [SwiftF0 0.3.0 的 PyPI 发布包](https://pypi.org/project/swift-f0/0.3.0/)，作者 Lars Nieradzik。[上游仓库](https://github.com/lars76/swift-f0) 的 MIT 许可随附于 LICENSE。

原样使用 wheel 中的 `swift_f0/model.onnx`，SHA-256 为 `6385e8c2ebc3872e82c9ff5946228de44cd3be77a750ea53698b7dbfe94b0a22`。沿用现有 ONNX Runtime，仅在 CPU 上运行，避免为该模型另装一套运行时。更新权重时同步核对输入采样率、帧步长、上下文和置信度。
