"""GitHub 源码包更新。退出后用便携 Python 独立执行，不能依赖待替换的业务模块。"""

from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import zipfile
import zlib
from pathlib import Path, PureWindowsPath

import requests


LIMIT = 128 << 20
REQUIRED = {"Music2Idea.exe", "app.pyw", "config/runtime.json", "core/updater.py", "ui/main_window.py"}
ROOT_FILES = REQUIRED | {"gui.py", "m2i.bat", "m2i.py", "logo.svg", "requirements.txt",
                         "README.md", "LICENSE", "AGENTS.md", ".gitignore"}
STATE = ".music2idea/archive-version.json"


def _managed(name: str) -> bool:
    parts = name.split("/")
    if any(not p or p.endswith((" ", ".")) or re.search(r'[\\:<>"|?*\x00-\x1f]', p)
           or PureWindowsPath(p).is_reserved() for p in parts):
        raise ValueError(f"不安全的源码包路径：{name}")
    if len(parts) == 1:
        return name in ROOT_FILES
    if parts[0] == "models":
        return len(parts) == 2 and (name.endswith(".yaml") or parts[1] == "download_checks.json")
    return parts[0] in {"core", "config", "ui", "skills", "docs", "scripts", "tests", "review"}


def _target(root: Path, name: str) -> Path:
    path = root / name
    resolved = path.resolve()
    if resolved != path or not resolved.is_relative_to(root):
        raise ValueError(f"更新路径包含链接：{name}")
    return path


def unpack(data: bytes, *, expected_tree: str = "") -> tuple[str, dict[str, bytes]]:
    files = {}
    seen = set()
    contents = {}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        revision = archive.comment.decode("ascii")
        if not re.fullmatch("[0-9a-f]{40}", revision):
            raise ValueError("缺少 GitHub 提交编号")
        if sum(item.file_size for item in archive.infolist()) > LIMIT:
            raise ValueError("源码包解压大小超限")
        prefix = archive.namelist()[0].split("/")[0] if archive.filelist else ""
        for item in archive.infolist():
            if item.is_dir():
                continue
            folder, _, name = item.filename.partition("/")
            if (not prefix.lower().startswith("musictoidea-") or folder != prefix
                    or stat.S_ISLNK(item.external_attr >> 16) or name.casefold() in seen):
                raise ValueError(f"异常源码包条目：{item.filename}")
            seen.add(name.casefold())
            managed = _managed(name)
            if managed or expected_tree:
                content = archive.read(item)
                if managed:
                    files[name] = content
                if expected_tree:
                    contents[name] = content
    if expected_tree:
        # 退出后的独立助手只依赖已核对的包摘要，不能导入正在替换的项目模块。
        from core.archive_routes import tree_id

        if tree_id(contents) != expected_tree:
            raise ValueError("镜像文件内容与上游版本不一致")
    if not REQUIRED <= files.keys():
        raise ValueError("源码包不完整")
    return revision, files


def _manifest(root: Path) -> dict:
    path = _target(root, STATE)
    if not path.exists():
        return {}
    state = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(state, dict) or not isinstance(state.get("files"), dict)
            or not re.fullmatch("[0-9a-f]{40}", str(state.get("revision", "")))):
        raise ValueError("本地更新记录损坏")
    return state


def _changes(root: Path, files: dict[str, bytes], state: dict) -> list[str]:
    changes = []
    for name, content in files.items():
        path = _target(root, name)
        # 上游没改过的文件保留用户本地版本。
        if path.is_file() and state.get("files", {}).get(name) == hashlib.sha256(content).hexdigest():
            continue
        if not path.exists() or path.read_bytes() != content:
            changes.append(name)
    # 只清理上次由更新器安装且此后未被编辑的旧文件。
    for name, digest in state.get("files", {}).items():
        if name not in files and _managed(name):
            path = _target(root, name)
            if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
                changes.append(name)
    return changes


def _version(revision: str, files: dict[str, bytes]) -> bytes:
    state = {"revision": revision, "files": {
        name: hashlib.sha256(content).hexdigest() for name, content in files.items()
    }}
    return json.dumps(state, ensure_ascii=False).encode()


def _download(url: str, timeout: float) -> bytes:
    # 读取超时只限制相邻数据之间的等待，另设整包时限以便慢速线路也能切换。
    deadline = time.monotonic() + max(60, timeout * 6)
    with requests.get(url, timeout=timeout, stream=True, allow_redirects=False) as resp:
        resp.raise_for_status()
        if resp.status_code != 200:
            raise ValueError(f"下载返回 HTTP {resp.status_code}")
        data = bytearray()
        for chunk in resp.iter_content(65536):
            if time.monotonic() > deadline:
                raise requests.Timeout("下载源码包超时")
            data.extend(chunk)
            if 4 <= len(data) and not data.startswith(b"PK\x03\x04"):
                raise ValueError("下载结果不是 ZIP 源码包")
            if len(data) > LIMIT:
                raise ValueError("源码包下载大小超限")
    return bytes(data)


def check(root: Path, branch: str, timeout: float, *, preference: str, locked: bool,
          allow_gitee: bool) -> tuple[str, tuple[str, ...], bytes | None, str]:
    from core import archive_routes as routes

    root = root.resolve()
    state = _manifest(root)
    version = routes.latest(branch, timeout, allow_gitee=allow_gitee and not locked, current=state.get("revision", ""))
    if version and version.revision == state.get("revision"):
        return version.revision, (), None, routes.OFFICIAL

    errors = []
    for source, url in routes.candidates(branch, version, timeout, preference=preference, locked=locked):
        try:
            data = _download(url, timeout)
            tree = version.tree if version and source != routes.OFFICIAL else ""
            revision, files = unpack(data, expected_tree=tree)
            if version and revision != version.revision:
                raise ValueError("源码包提交号与目标版本不符")
            break
        except (requests.RequestException, ValueError, zipfile.BadZipFile, RuntimeError, EOFError, zlib.error) as exc:
            errors.append(f"{source}：{exc}")
    else:
        raise ValueError("所有源码包线路均失败。\n" + "\n".join(errors))

    if revision == state.get("revision"):
        return revision, (), None, source
    changes = _changes(root, files, state)
    if not changes:
        # 初次解压没有版本记录，只有与官方包逐文件一致时才能建立基线。
        path = _target(root, STATE)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(_version(revision, files))
        Path(tmp.name).replace(path)
    return revision, tuple(changes), data if changes else None, source


def install(root: Path, data: bytes) -> None:
    root = root.resolve()
    if (root / ".git").exists():
        raise ValueError("禁止向 Git 工作区覆盖安装源码包")
    revision, files = unpack(data)
    changes = _changes(root, files, _manifest(root))
    files[STATE] = _version(revision, files)
    changes.append(STATE)
    parent = _target(root, ".music2idea/backups")
    parent.mkdir(parents=True, exist_ok=True)
    backup = Path(tempfile.mkdtemp(prefix=revision[:8] + "-", dir=parent))
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp)
        for name in changes:
            path = _target(root, name)
            if name in files:
                (stage / name).parent.mkdir(parents=True, exist_ok=True)
                (stage / name).write_bytes(files[name])
            if path.exists():
                (backup / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, backup / name)
        applied = []
        try:
            for name in changes:
                path = _target(root, name)
                path.parent.mkdir(parents=True, exist_ok=True)
                if name in files:
                    (stage / name).replace(path)
                else:
                    path.unlink()
                applied.append(name)
        except Exception:
            for name in reversed(applied):
                if (backup / name).exists():
                    shutil.copy2(backup / name, root / name)
                else:
                    (root / name).unlink()
            raise


def launch(root: Path, data: bytes, pid: int) -> None:
    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
        tmp.write(data)
    try:
        subprocess.Popen([sys.executable, "-I", str(Path(__file__).resolve()), str(pid), tmp.name,
                          hashlib.sha256(data).hexdigest()], cwd=root,
                         creationflags=subprocess.CREATE_NO_WINDOW)
    except OSError:
        Path(tmp.name).unlink(missing_ok=True)
        raise


def _main():
    import _winapi
    import ctypes

    root = Path.cwd()
    package = Path(sys.argv[2])
    try:
        try:
            handle = _winapi.OpenProcess(0x100000, False, int(sys.argv[1]))
        except OSError as exc:
            if exc.winerror != 87:  # 进程已经退出
                raise
        else:
            try:
                if _winapi.WaitForSingleObject(handle, 120000) != 0:
                    raise TimeoutError("等待主窗口退出超时")
            finally:
                _winapi.CloseHandle(handle)
        data = package.read_bytes()
        if hashlib.sha256(data).hexdigest() != sys.argv[3]:
            raise ValueError("下载的源码包已变化")
        install(root, data)
        subprocess.Popen([str(root / "Music2Idea.exe")], cwd=root)
    except Exception as exc:
        ctypes.windll.user32.MessageBoxW(None, f"{exc}\n旧文件备份目录：{root / '.music2idea/backups'}",
                                        "Music2Idea 更新或重启失败", 16)
    finally:
        package.unlink(missing_ok=True)


if __name__ == "__main__":
    _main()
