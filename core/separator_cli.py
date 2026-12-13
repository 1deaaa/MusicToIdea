"""从便携环境启动分离命令，并协调 Windows 下的 CUDA 动态库。"""

import sys

from core.ort_runtime import ensure_ort_cuda_dlls


def _preload_windows_onnxruntime_dependencies(_separator) -> None:
    ensure_ort_cuda_dlls()


def main() -> None:
    from audio_separator.utils.cli import main as separator_main

    if sys.platform == "win32":
        from audio_separator.separator import Separator

        # 仅在分离子进程内替换上游的无条件预加载，复用转谱的防混载策略。
        Separator.preload_onnxruntime_dependencies = _preload_windows_onnxruntime_dependencies

    sys.argv[0] = "audio-separator"
    separator_main()


if __name__ == "__main__":
    main()
