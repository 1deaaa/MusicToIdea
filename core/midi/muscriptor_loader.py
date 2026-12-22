"""MuScriptor 0.4.0 的本地权重加载，控制 Windows 上的提交内存峰值。"""

import sys
from pathlib import Path

import torch


def _copy_weights(model, reader, keys):
    """逐个读入张量，禁止形状广播以及缺失、多余或重名的权重。"""
    targets = model.state_dict()
    if len(keys) != len(reader.keys()) or keys.keys() != targets.keys():
        raise ValueError("MuScriptor 权重名称与模型结构不一致，请核对模型与 config.json")
    for name, source in keys.items():
        tensor = reader.get_tensor(source)
        if targets[name].shape != tensor.shape:
            raise ValueError(f"MuScriptor 权重形状与模型不符：{source}")
        targets[name].copy_(tensor)
        del tensor


def load_cpu(weights_path: Path, dtype: torch.dtype):
    """Windows 上用 safetensors 的按需读取后端，旧版环境继续调用上游加载器。"""
    from muscriptor import transcription_model as mt
    from safetensors import safe_open

    reader = None
    if sys.platform == "win32":
        try:
            reader = safe_open(weights_path, framework="pt", device="cpu", backend="pread")
        except TypeError as exc:
            if "backend" not in str(exc):
                raise
    if reader is None:
        return mt.TranscriptionModel.load_model(weights_path=weights_path, device="cpu", dtype=dtype)

    # 沿用项目锁定的 0.4.0 架构、键名转换与词表。只在 CPU 上保留一份完整参数。
    device = torch.device("cpu")
    with reader as source:
        model = mt._build_model(device, mt._resolve_config(weights_path, weights_path))
        model.eval()
        keys = mt._remap_single_codebook_keys({name: name for name in source.keys()})
        _copy_weights(model, source, keys)
    if dtype != torch.float32:
        model.to(dtype)
        # 与上游相同，条件编码器的低电平频谱计算保留全精度。
        model.condition_provider.float()
    tokenizer = mt.MT3Tokenizer(instrument_vocabulary="MT3_FULL_PLUS", max_shift_steps=1001)
    return mt.TranscriptionModel(model=model, tokenizer=tokenizer, device=device)
