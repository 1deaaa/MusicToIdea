"""为分离和转谱统一管理 ONNX Runtime 的 CUDA 动态库加载。"""

import contextlib
import io
import sys

_ORT_DLLS_PRELOADED: bool = False


@contextlib.contextmanager
def suppress_windows_dll_error_dialogs():
    """在 Windows 探测/加载动态库期间静默系统错误弹窗（防止 pythonw.exe 弹出“无法找到入口”模态框）。"""
    if sys.platform != "win32":
        yield
        return
    import ctypes

    k32 = ctypes.windll.kernel32
    old_mode = ctypes.c_uint(0)
    # SEM_FAILCRITICALERRORS (0x0001) | SEM_NOOPENFILEERRORBOX (0x8000)
    ok = bool(k32.SetThreadErrorMode(0x8001, ctypes.byref(old_mode)))
    try:
        yield
    finally:
        if ok:
            try:
                k32.SetThreadErrorMode(old_mode.value, None)
            except Exception:
                pass


def _is_cudnn9_already_loaded() -> bool:
    """检查当前进程是否已由 PyTorch 载入 cuDNN 9（避免再加载不同小版本 nvidia-cudnn-cu12 引发符号冲突）。"""
    if sys.platform == "win32":
        try:
            import ctypes

            if ctypes.windll.kernel32.GetModuleHandleW("cudnn64_9.dll"):
                return True
        except Exception:
            pass
    try:
        torch = sys.modules.get("torch")
        if torch is not None:
            ver = torch.backends.cudnn.version()
            if ver and int(ver) >= 90000:
                return True
    except Exception:
        pass
    return False


def ensure_ort_cuda_dlls() -> None:
    """在创建 ONNX Runtime GPU 会话前安全预加载 CUDA 12/cuDNN 9 动态库（幂等、防混载冲突与弹窗）。"""
    global _ORT_DLLS_PRELOADED
    if _ORT_DLLS_PRELOADED:
        return
    _ORT_DLLS_PRELOADED = True
    try:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            # 若进程内 PyTorch 已载入 cuDNN 9（CUDA 11.8/12.x/13.x 均自带 cudnn64_9.dll），严禁再加载
            # site-packages/nvidia/cudnn/bin 中不同小版本的 cudnn*_9.dll，仅预加载对应 CUDA 运行库。
            need_cudnn = not _is_cudnn9_already_loaded()
            with (
                suppress_windows_dll_error_dialogs(),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                ort.preload_dlls(cuda=True, cudnn=need_cudnn)
    except Exception:
        pass
