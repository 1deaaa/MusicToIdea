"""
init_env.py - 项目专用运行环境初始化脚本

由 pyloader.ps1 在便携 Python 就绪后自动调用，仅安装运行环境所需的核心组件：
  1. PyTorch（自动检测 NVIDIA 显卡，按需安装 CUDA 或 CPU 版本）
  2. FFmpeg 运行时（通过 imageio-ffmpeg 提供并同步至 .runtime/ffmpeg/）

模型权重文件（.ckpt）已移至图形界面中按需检测、多线路下载或网盘导入，
部署阶段不再阻塞等待数 GB 的模型下载。
"""

import os
import shutil
import subprocess
import sys


# ============ 项目运行环境配置 ============
TORCH_VERSION = "2.4.1"
TORCHAUDIO_VERSION = "2.4.1"
TORCHVISION_VERSION = "0.19.1"
CUDA_VERSION = "cu118"

IMAGEIO_FFMPEG_VERSION = "0.6.0"

# PyPI 与 PyTorch 镜像回退列表（兼顾国内高速镜像与海外/全局代理环境）
PYPI_MIRRORS = (
    "https://pypi.tuna.tsinghua.edu.cn/simple",
    "https://mirrors.aliyun.com/pypi/simple/",
    "https://pypi.org/simple",
)
TORCH_CUDA_INDEX = f"https://download.pytorch.org/whl/{CUDA_VERSION}"
TORCH_ALIYUN_INDEX = f"https://mirrors.aliyun.com/pytorch-wheels/{CUDA_VERSION}/"
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
# =========================================

ENV_DIR = ".runtime/python"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
FFMPEG_RUNTIME_DIR = os.path.join(BASE_DIR, ".runtime", "ffmpeg")
FFMPEG_RUNTIME_EXE = os.path.join(FFMPEG_RUNTIME_DIR, "ffmpeg.exe")


def ensure_ffmpeg():
    """校验由 imageio-ffmpeg 提供的 FFmpeg 可执行文件并同步到便携运行目录。"""
    try:
        import imageio_ffmpeg
    except Exception as exc:
        raise RuntimeError(
            f"imageio-ffmpeg 不可用: {exc}。"
            f"请确认网络正常并安装了 imageio-ffmpeg=={IMAGEIO_FFMPEG_VERSION}。"
        ) from exc

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    if not ffmpeg_exe or not os.path.exists(ffmpeg_exe):
        raise RuntimeError("imageio-ffmpeg 未能提供可用的 ffmpeg 可执行文件。")

    os.makedirs(FFMPEG_RUNTIME_DIR, exist_ok=True)

    should_copy = True
    if os.path.exists(FFMPEG_RUNTIME_EXE):
        try:
            should_copy = (
                os.path.getsize(FFMPEG_RUNTIME_EXE) != os.path.getsize(ffmpeg_exe)
                or os.path.getmtime(FFMPEG_RUNTIME_EXE) < os.path.getmtime(ffmpeg_exe)
            )
        except OSError:
            should_copy = True

    if should_copy:
        shutil.copy2(ffmpeg_exe, FFMPEG_RUNTIME_EXE)

    print(f"[+] 正在使用 imageio-ffmpeg 运行时: {FFMPEG_RUNTIME_EXE}")
    return FFMPEG_RUNTIME_EXE


def check_nvidia_gpu():
    """检测本机是否具备 NVIDIA 显卡，以决定安装 CUDA 版或 CPU 版 PyTorch。"""
    try:
        system_root = os.environ.get("SystemRoot", r"C:\Windows")
        ps_exe = os.path.join(system_root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe")
        if not os.path.exists(ps_exe):
            ps_exe = shutil.which("pwsh") or shutil.which("powershell") or "powershell"

        cmd = f'"{ps_exe}" -Command "Get-CimInstance win32_VideoController | Select-Object -ExpandProperty Name"'
        output = subprocess.check_output(cmd, shell=True).decode("utf-8", errors="ignore")
        if "NVIDIA" in output.upper():
            print("[+] 检测到 NVIDIA 显卡，将安装 CUDA 版 PyTorch。")
            return True

        print("[-] 未检测到 NVIDIA 显卡，将安装 CPU 版 PyTorch。")
        return False
    except Exception as exc:
        print(f"[-] 显卡检测失败 ({exc})，默认安装 CPU 版 PyTorch。")
        return False


def _format_pip_failure(description, error):
    """将 pip 异常退出信息转化为面向普通用户的中文排查建议。"""
    task_name = description.rstrip(".。！!…") or "项目依赖安装"
    return (
        f"{task_name}未完成（pip 退出码 {error.returncode}）。\n\n"
        "请先查看上方 pip 的红色报错，并按对应情况处理：\n"
        "1. 出现 ReadTimeout / timed out：当前镜像源响应超时，请尝试切换代理/网络后重试。\n"
        "2. 出现 hashes / Expected / Got：下载内容校验不一致，请切换网络或关闭下载拦截后重试。\n"
        "3. 出现 No matching distribution found：镜像同步延迟，请稍后重试。\n"
        "4. 出现 Access is denied / Permission denied：请关闭占用文件的程序并检查安全软件拦截。\n\n"
        "提示：PyTorch CUDA 版体积超过 2GB，请耐心等待并确保磁盘剩余空间充足。"
    )


def run_pip_with_fallback(py_exe, candidate_arg_lists, description=""):
    """按优先级依次尝试多组镜像参数运行 pip，全部失败后再抛出友好错误。"""
    if description:
        print(f"[*] {description}")

    last_error = None
    for idx, args in enumerate(candidate_arg_lists, start=1):
        cmd = [
            py_exe,
            "-m",
            "pip",
            "install",
            "--isolated",
            "--no-user",
            "--default-timeout=30",
            "--retries=2",
        ] + args
        print(f"    [{idx}/{len(candidate_arg_lists)}] 尝试安装源: {' '.join(args[:4])}")
        try:
            subprocess.run(cmd, check=True)
            return
        except subprocess.CalledProcessError as exc:
            last_error = exc
            print(f"    [!] 当前源失败（退出码 {exc.returncode}），准备切换下一备用源...")

    raise RuntimeError(_format_pip_failure(description, last_error)) from last_error


def install_all(py_exe, has_gpu):
    """按顺序安装 PyTorch 与 FFmpeg 运行时，跳过大模型阻塞下载。"""
    print("[*] 模型权重文件已切换为启动后在界面中按需检测与下载，本次部署无需漫长等待。")

    suffix = f"+{CUDA_VERSION}" if has_gpu else "+cpu"
    torch_pkgs = [
        f"torch=={TORCH_VERSION}{suffix}",
        f"torchaudio=={TORCHAUDIO_VERSION}{suffix}",
        f"torchvision=={TORCHVISION_VERSION}{suffix}",
    ]

    if has_gpu:
        torch_candidates = [
            ["-i", PYPI_MIRRORS[0], "--find-links", TORCH_ALIYUN_INDEX] + torch_pkgs,
            ["-i", PYPI_MIRRORS[1], "--find-links", TORCH_ALIYUN_INDEX] + torch_pkgs,
            ["--index-url", TORCH_CUDA_INDEX, "--extra-index-url", PYPI_MIRRORS[2]] + torch_pkgs,
        ]
        desc = f"正在安装 PyTorch {TORCH_VERSION}+{CUDA_VERSION} (CUDA 加速版)..."
    else:
        torch_candidates = [
            ["-i", PYPI_MIRRORS[0], "--extra-index-url", TORCH_CPU_INDEX] + torch_pkgs,
            ["-i", PYPI_MIRRORS[1], "--extra-index-url", TORCH_CPU_INDEX] + torch_pkgs,
            ["--index-url", TORCH_CPU_INDEX, "--extra-index-url", PYPI_MIRRORS[2]] + torch_pkgs,
        ]
        desc = f"正在安装 PyTorch {TORCH_VERSION}+cpu (CPU 兼容版)..."

    run_pip_with_fallback(py_exe, torch_candidates, desc)

    ffmpeg_candidates = [
        ["-i", mirror, f"imageio-ffmpeg=={IMAGEIO_FFMPEG_VERSION}"]
        for mirror in PYPI_MIRRORS
    ]
    run_pip_with_fallback(
        py_exe,
        ffmpeg_candidates,
        f"正在安装 imageio-ffmpeg {IMAGEIO_FFMPEG_VERSION}...",
    )

    ensure_ffmpeg()
    print("[+] 运行环境初始化完成。")


def main():
    """执行项目专用环境初始化入口。"""
    print("=" * 56)
    print("  RoFormer-GUI 运行环境初始化")
    print("  (PyTorch CUDA/CPU + FFmpeg 运行时；模型改在界面内按需下载)")
    print("=" * 56)

    # 隔离宿主环境，确保全部依赖安装在便携目录内
    os.environ.pop("PYTHONPATH", None)
    os.environ.pop("PYTHONHOME", None)
    os.environ["PYTHONNOUSERSITE"] = "1"
    os.environ["PIP_USER"] = "0"

    os.chdir(BASE_DIR)

    py_exe = os.path.abspath(os.path.join(ENV_DIR, "python.exe"))
    if not os.path.exists(py_exe):
        raise RuntimeError(f"未找到便携 Python ({py_exe})。请先运行“一键启动GUI.bat”。")

    has_gpu = check_nvidia_gpu()
    install_all(py_exe, has_gpu)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[ERROR] 部署被用户取消。下次请重新运行“一键启动GUI.bat”。")
        sys.exit(1)
    except Exception as exc:
        print("\n[ERROR] 环境初始化没有完成。")
        print(f"具体原因：{exc}")
        print("\n请阅读程序目录中的“必看说明.txt”，按其中的网络、代理和离线建议处理。")
        sys.exit(1)
