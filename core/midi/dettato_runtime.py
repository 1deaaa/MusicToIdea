"""为 Dettato 2.0.1 的三个推理入口绑定设备精度，不修改第三方包或全局状态。"""

from functools import lru_cache
from inspect import unwrap
from types import FunctionType

import torch

from core.cuda_policy import cuda_precision, cuda_ready


def dettato_device() -> str:
    return "cuda" if cuda_ready() else "cpu"


def _with_precision(method, autocast):
    # 上游 windows 和 predict 在调用网络前用模块级 _autocast 固定进入 BF16。
    # 给这两个方法独立的全局名称表，保留原有分窗、拼接算法及 no_grad。
    original = unwrap(method)
    if "_autocast" not in original.__code__.co_names:
        raise RuntimeError("Dettato 混合精度入口已变更，请检查依赖版本。")
    local = FunctionType(original.__code__, {**original.__globals__, "_autocast": autocast},
                         original.__name__, original.__defaults__, original.__closure__)
    local.__kwdefaults__ = original.__kwdefaults__
    return torch.no_grad()(local)


@lru_cache(maxsize=3)
def _engines(precision):
    from dettato.drums import DrumTranscriber
    from dettato.grouper.core import Grouper
    from dettato.transcriber import Transcriber

    if precision == "BF16":
        return Transcriber, Grouper, DrumTranscriber

    def autocast(device):
        return torch.autocast("cuda", dtype=torch.float16, enabled=precision == "FP16")

    class Notes(Transcriber):
        windows = _with_precision(Transcriber.windows, autocast)

    class Groups(Grouper):
        predict = _with_precision(Grouper.predict, autocast)

    class Drums(DrumTranscriber):
        def _autocast(self):
            return autocast(self.device)

    return Notes, Groups, Drums


def engines(device, precision=None):
    if device == "cpu":
        # 原生 CPU 分支本就禁用混合精度。
        return _engines("BF16")
    return _engines(precision or cuda_precision())


def load_notes(network, thresholds, device, precision=None, log=None, batch_limit=2):
    from dettato.transcriber.model import LaneGRU

    precision = (precision or cuda_precision()) if device == "cuda" else "FP32"
    if precision != "BF16":
        for layer in network.modules():
            if isinstance(layer, LaneGRU):
                # 这一层还会显式转换权重，关闭后沿用模型自带的 FP32 GRU。
                layer.bf16 = False
    Notes, _, _ = engines(device, precision)

    class WindowedNotes(Notes):
        def windows(self, audio, hop_frac=0.25, batch=2, *args, **kwargs):
            total = len(self._layout(len(audio), hop_frac)[3])
            completed = 0
            for output in super().windows(audio, hop_frac, min(batch, batch_limit), *args, **kwargs):
                completed += len(output[0])
                if log and (completed <= batch_limit or completed == total or completed % 10 == 0):
                    log(f"    [Dettato] 音符检测 {completed}/{total} 窗")
                yield output

    return WindowedNotes(network, thresholds, device)
