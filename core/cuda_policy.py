"""分轨与转谱共用的 CUDA 可用性和原生精度选择。"""

from functools import lru_cache
import logging


@lru_cache(maxsize=None)
def _kernel_works(index: int) -> bool:
    """驱动能枚举设备时，便携包仍可能缺少该架构的计算内核。"""
    import torch

    try:
        # 回读结果让异步内核错误在探测时暴露。
        return torch.ones(1, device=f"cuda:{index}").item() == 1
    except torch.cuda.OutOfMemoryError:
        raise
    except RuntimeError as exc:
        logging.getLogger(__name__).warning("CUDA:%d 计算探测失败，使用 CPU：%s", index, exc)
        return False


def cuda_ready() -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    try:
        return _kernel_works(torch.cuda.current_device())
    except torch.cuda.OutOfMemoryError:
        # 临时显存不足不能永久禁用本进程的 GPU。
        return False


def architecture(major: int, minor: int) -> str:
    if major == 7:
        return "Turing" if minor >= 5 else "Volta"
    if major == 8:
        return "Ada" if minor == 9 else "Ampere"
    return {5: "Maxwell", 6: "Pascal", 9: "Hopper", 10: "Blackwell", 12: "Blackwell"}.get(
        major, f"SM{major}.{minor}"
    )


def cuda_precision(requested: str = "BF16", device="cuda") -> str:
    """调用方已选定 CUDA 设备。保留显式低精度限制，不启用模拟 BF16。"""
    import torch

    major, _ = torch.cuda.get_device_capability(device)
    if requested == "BF16" and major >= 8:
        # PyTorch 默认也把可创建 BF16 张量的模拟设备算作支持。
        with torch.cuda.device(device):
            if torch.cuda.is_bf16_supported(including_emulation=False):
                return "BF16"
    if requested in ("BF16", "FP16") and major >= 7:
        return "FP16"
    return "FP32"


def precision_failure(error: RuntimeError) -> bool:
    """仅重试精度相关的算子错误，避免吞掉权重、驱动和输入错误。"""
    message = str(error).lower()
    return any(word in message for word in ("bfloat16", "bf16", "half", "float16", "fp16")) and any(
        word in message for word in ("not implemented", "not supported", "unsupported", "does not support",
                                      "expected scalar type", "must have the same dtype")
    )


def lower_precision_mode(mode: str) -> str:
    """按兼容性顺序尝试下一种 CUDA 计算模式。"""
    return {"BF16": "FP16", "FP16": "FP32"}[mode]
