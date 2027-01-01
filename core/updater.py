"""Git 双远端和 GitHub 源码包更新入口。"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from core.app_prefs import AppPrefs, load_app_prefs
from core import archive_routes, archive_update

_USER_AGENT = "Music2Idea-Updater/1.0"
_DEP_FILES = ("config/runtime.json", "requirements.txt")
_LAUNCHER_EXE = "Music2Idea.exe"


@dataclass(frozen=True)
class UpdateRemote:
    """声明式上游 Git 远端配置（来自 config/runtime.json 的 update.remotes）。"""

    remote_id: str
    name: str
    region: str
    url: str
    probe_url: str


@dataclass(frozen=True)
class UpdateConfig:
    """声明式更新配置。"""

    enabled: bool
    branch: str
    check_timeout_s: float
    remotes: Tuple[UpdateRemote, ...]


@dataclass(frozen=True)
class UpdateCheckResult:
    """一次上游更新探测的结果快照。"""

    status: str  # "up_to_date" | "update_available" | "dirty" | "not_git" | "no_git_cli" | "wrong_branch" | "diverged" | "error"
    message: str
    current_branch: str = ""
    remote_id: str = ""
    remote_name: str = ""
    remote_url: str = ""
    behind_count: int = 0
    ahead_count: int = 0
    changed_files: Tuple[str, ...] = field(default_factory=tuple)
    needs_exe_replace: bool = False
    needs_dep_sync: bool = False
    latest_summary: str = ""
    archive: bytes | None = field(default=None, repr=False)


def _default_update_config() -> UpdateConfig:
    return UpdateConfig(
        enabled=True,
        branch="main",
        check_timeout_s=8.0,
        remotes=(
            UpdateRemote(
                remote_id="origin",
                name="GitHub 官方源",
                region="global",
                url=archive_routes.REPO + ".git",
                probe_url="https://github.com/1deaaa/MusicToIdea.git/info/refs?service=git-upload-pack",
            ),
            UpdateRemote(
                remote_id="gitee",
                name="Gitee 国内源",
                region="cn",
                url=archive_routes.GITEE_REPO + ".git",
                probe_url="https://gitee.com/aideaaa/audio-separation.git/info/refs?service=git-upload-pack",
            ),
        ),
    )


def load_update_config(base_dir: str | Path) -> UpdateConfig:
    """从 config/runtime.json 加载 update 配置段，缺失时回退内置默认双源。"""
    cfg_path = Path(base_dir) / "config" / "runtime.json"
    fallback = _default_update_config()
    if not cfg_path.is_file():
        return fallback
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        sec = raw.get("update") if isinstance(raw, dict) else None
        if not isinstance(sec, dict):
            return fallback
        remotes_raw = sec.get("remotes") or []
        remotes: List[UpdateRemote] = []
        for item in remotes_raw:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "").strip()
            if not url:
                continue
            remotes.append(
                UpdateRemote(
                    remote_id=str(item.get("id") or "origin").strip(),
                    name=str(item.get("name") or url).strip(),
                    region=str(item.get("region") or "auto").strip().lower(),
                    url=url,
                    probe_url=str(item.get("probeUrl") or f"{url}/info/refs?service=git-upload-pack").strip(),
                )
            )
        if not remotes:
            remotes = list(fallback.remotes)
        timeout_ms = int(sec.get("checkTimeoutMs") or 8000)
        return UpdateConfig(
            enabled=bool(sec.get("enabled", True)),
            branch=str(sec.get("branch") or "main").strip(),
            check_timeout_s=max(3.0, timeout_ms / 1000.0),
            remotes=tuple(remotes),
        )
    except (OSError, ValueError, TypeError):
        return fallback


def _probe_remote_latency(remote: UpdateRemote, timeout_s: float) -> Optional[float]:
    """轻量探测 Git HTTP 端点连通性与首包耗时（秒），避免 GitHub API 403 限流。"""
    headers = {"User-Agent": "git/2.40 " + _USER_AGENT}
    start = time.monotonic()
    try:
        with requests.get(
            remote.probe_url,
            headers=headers,
            stream=True,
            allow_redirects=True,
            timeout=(timeout_s, timeout_s),
        ) as resp:
            if 200 <= resp.status_code < 400:
                return time.monotonic() - start
    except requests.RequestException:
        return None
    return None


def order_update_remotes(
    remotes: Tuple[UpdateRemote, ...],
    *,
    update_source: str = "auto",
    lock_official: bool = False,
    timeout_s: float = 4.0,
) -> List[UpdateRemote]:
    """按偏好与并发探测延迟排定上游远端优先级（无任何偏向国内源的硬编码阈值）。"""
    items = list(remotes)
    if len(items) <= 1:
        return items

    src = (update_source or "auto").strip().lower()
    if src == "github" or (src == "auto" and lock_official):
        return sorted(items, key=lambda r: (0 if r.region == "global" or "github" in r.url.lower() else 1))
    if src == "gitee":
        return sorted(items, key=lambda r: (0 if r.remote_id.lower() == "gitee" or "gitee" in r.url.lower() else 1))

    with ThreadPoolExecutor(max_workers=len(items)) as pool:
        futs = [(r, pool.submit(_probe_remote_latency, r, min(timeout_s, 4.0))) for r in items]
        scored = [(r, f.result()) for r, f in futs]

    scored.sort(key=lambda pair: (0 if pair[1] is not None else 1, pair[1] if pair[1] is not None else 9999.0))
    return [pair[0] for pair in scored]


def _run_git(base_dir: Path, args: List[str], timeout_s: float = 20.0) -> Tuple[int, str, str]:
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    proc = subprocess.run(
        ["git", *args],
        cwd=str(base_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
        creationflags=creation_flags,
    )
    return proc.returncode, (proc.stdout or "").strip(), (proc.stderr or "").strip()


def _find_local_git_remote_name(base_dir: Path, target: UpdateRemote) -> Optional[str]:
    """匹配本地已配置的 git remote 名称，未匹配时回退使用远端 URL。"""
    rc, out, _ = _run_git(base_dir, ["remote", "-v"], timeout_s=5.0)
    if rc != 0:
        return None
    target_norm = target.url.rstrip("/").lower().removesuffix(".git")
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            name, url = parts[0], parts[1].rstrip("/").lower().removesuffix(".git")
            if url == target_norm or name.lower() == target.remote_id.lower():
                return name
    return None


def check_for_updates(base_dir: str | Path, prefs: Optional[AppPrefs] = None) -> UpdateCheckResult:
    """检查上游更新。源码包首次核对一致后记录版本，不修改程序文件。"""
    root = Path(base_dir)
    cfg = load_update_config(root)
    if not cfg.enabled:
        return UpdateCheckResult(status="up_to_date", message="当前配置未启用自动更新。")

    if not (root / ".git").exists():
        if not (root / "app.pyw").is_file() or not (root / _LAUNCHER_EXE).is_file():
            return UpdateCheckResult(status="not_git", message="未找到完整的 Music2Idea 安装目录。")
        upstreams = {r.url.rstrip("/").removesuffix(".git").lower() for r in cfg.remotes}
        if archive_routes.REPO.lower() not in upstreams:
            return UpdateCheckResult(status="error", message="源码包更新需要配置 GitHub 官方源。")
        options = prefs if prefs is not None else load_app_prefs(root)
        try:
            revision, changed, package, source = archive_update.check(
                root, cfg.branch, cfg.check_timeout_s, preference=options.update_source,
                locked=options.lock_official_source, allow_gitee=archive_routes.GITEE_REPO.lower() in upstreams,
            )
        except Exception as exc:
            return UpdateCheckResult(status="error", message=f"检查源码包失败：{exc}")
        return UpdateCheckResult(
            status="update_available" if changed else "up_to_date",
            message=(f"源码包 {revision[:8]} 有 {len(changed)} 个文件不同（来自 {source}）。"
                     if changed else f"源码包已是最新版本（通过 {source} 核对）。"),
            remote_name=source, current_branch=cfg.branch,
            changed_files=changed, archive=package, latest_summary=revision[:8],
        )

    if shutil.which("git") is None:
        return UpdateCheckResult(
            status="no_git_cli",
            message="当前目录含 Git 版本记录，请安装 Git 后更新，或将官方 ZIP 解压到新目录独立使用。",
        )

    try:
        rc, branch, err = _run_git(root, ["symbolic-ref", "--short", "HEAD"], timeout_s=5.0)
        if rc != 0 or not branch:
            return UpdateCheckResult(
                status="wrong_branch",
                message="当前处于游离 HEAD 状态，已跳过自动更新以保护现场。",
            )
        if branch != cfg.branch:
            return UpdateCheckResult(
                status="wrong_branch",
                current_branch=branch,
                message=f"当前位于分支 {branch}（默认跟踪 {cfg.branch}），已跳过自动更新。",
            )

        rc_st, st_out, _ = _run_git(root, ["status", "--porcelain"], timeout_s=8.0)
        if rc_st == 0 and st_out:
            return UpdateCheckResult(
                status="dirty",
                current_branch=branch,
                message="检测到本地存在未提交修改，已跳过自动更新以免覆盖你的改动。",
            )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return UpdateCheckResult(status="error", message=f"检查本地仓库状态失败：{exc}")

    eff_prefs = prefs if prefs is not None else load_app_prefs(root)
    ordered = order_update_remotes(
        cfg.remotes,
        update_source=eff_prefs.update_source,
        lock_official=eff_prefs.lock_official_source,
        timeout_s=cfg.check_timeout_s,
    )

    errors: List[str] = []
    for remote in ordered:
        local_name = _find_local_git_remote_name(root, remote)
        fetch_target = local_name or remote.url
        try:
            rc_f, _, err_f = _run_git(
                root,
                ["fetch", "--quiet", fetch_target, cfg.branch],
                timeout_s=max(12.0, cfg.check_timeout_s * 2.5),
            )
            if rc_f != 0:
                errors.append(f"{remote.name}：{err_f or 'fetch 失败'}")
                continue

            rc_c, counts, err_c = _run_git(
                root,
                ["rev-list", "--left-right", "--count", "HEAD...FETCH_HEAD"],
                timeout_s=6.0,
            )
            if rc_c != 0 or not counts:
                errors.append(f"{remote.name}：{err_c or '无法比较提交差异'}")
                continue

            parts = counts.split()
            ahead = int(parts[0]) if len(parts) > 0 and parts[0].isdigit() else 0
            behind = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0

            if behind == 0:
                return UpdateCheckResult(
                    status="up_to_date",
                    current_branch=branch,
                    remote_id=fetch_target,
                    remote_name=remote.name,
                    remote_url=remote.url,
                    ahead_count=ahead,
                    behind_count=0,
                    message=f"已是最新版本（已通过 {remote.name} 核对）。",
                )

            if ahead > 0:
                return UpdateCheckResult(
                    status="diverged",
                    current_branch=branch,
                    remote_id=fetch_target,
                    remote_name=remote.name,
                    remote_url=remote.url,
                    ahead_count=ahead,
                    behind_count=behind,
                    message=f"本地领先 {ahead} 个提交、落后 {behind} 个提交（与 {remote.name} 分叉），请手动合并。",
                )

            rc_d, diff_out, _ = _run_git(root, ["diff", "--name-only", "HEAD..FETCH_HEAD"], timeout_s=8.0)
            changed = tuple(line.strip().replace("\\", "/") for line in diff_out.splitlines() if line.strip()) if rc_d == 0 else ()
            needs_exe = any(p.lower() == _LAUNCHER_EXE.lower() for p in changed)
            needs_deps = any(p.lower() in {d.lower() for d in _DEP_FILES} for p in changed)

            rc_l, log_out, _ = _run_git(root, ["log", "-1", "--pretty=%s", "FETCH_HEAD"], timeout_s=5.0)
            summary = log_out if rc_l == 0 else ""

            return UpdateCheckResult(
                status="update_available",
                current_branch=branch,
                remote_id=fetch_target,
                remote_name=remote.name,
                remote_url=remote.url,
                ahead_count=0,
                behind_count=behind,
                changed_files=changed,
                needs_exe_replace=needs_exe,
                needs_dep_sync=needs_deps,
                latest_summary=summary,
                message=f"发现 {behind} 个新提交（来自 {remote.name}）。",
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            errors.append(f"{remote.name}：{exc}")

    return UpdateCheckResult(
        status="error",
        message="无法连接 GitHub 或 Gitee 检查更新：\n" + "\n".join(errors),
    )


def apply_fast_forward_update(base_dir: str | Path, info: UpdateCheckResult) -> Tuple[bool, str]:
    """在不涉及运行中 EXE 文件锁时执行安全快进合并。"""
    root = Path(base_dir)
    if info.status != "update_available":
        return False, info.message
    if info.archive is not None:
        return False, "源码包更新需先退出软件。"
    if info.needs_exe_replace:
        return False, "本次更新包含启动器 Music2Idea.exe，需退出后由辅助脚本拉取并重启。"

    rc, out, err = _run_git(root, ["merge", "--ff-only", "FETCH_HEAD"], timeout_s=20.0)
    if rc == 0:
        return True, out or "已成功拉取最新更新。"
    return False, err or "快进更新失败，请检查工作区状态。"


def launch_deferred_update_and_restart(base_dir: str | Path, info: UpdateCheckResult, pid: Optional[int] = None) -> Tuple[bool, str]:
    """启动独立批处理：等待当前进程退出 → git pull --ff-only → 重新拉起 Music2Idea.exe。"""
    root = Path(base_dir).resolve()
    cfg = load_update_config(root)
    wait_pid = int(pid if pid is not None else os.getpid())
    if info.archive is not None:
        try:
            archive_update.launch(root, info.archive, wait_pid)
            return True, "退出后将安装已检查的源码包并重启。"
        except OSError as exc:
            return False, f"启动源码包更新助手失败：{exc}"
    fetch_target = info.remote_id or info.remote_url or "origin"
    branch = info.current_branch or cfg.branch
    exe_path = root / _LAUNCHER_EXE

    script_lines = [
        "@echo off",
        "chcp 65001 >nul",
        "title Music2Idea 更新中",
        "echo 正在等待 Music2Idea 退出...",
        ":waitloop",
        f'tasklist /FI "PID eq {wait_pid}" 2>nul | find /I "{wait_pid}" >nul',
        "if not errorlevel 1 (",
        "  timeout /t 1 /nobreak >nul",
        "  goto waitloop",
        ")",
        f'cd /d "{root}"',
        f'echo 正在从 {info.remote_name or fetch_target} 拉取更新...',
        f'git pull --ff-only "{fetch_target}" "{branch}"',
        "if errorlevel 1 (",
        "  echo 更新失败，请检查网络或本地修改后重试。",
        "  pause",
        "  exit /b 1",
        ")",
        f'if exist "{exe_path}" (start "" "{exe_path}")',
        'del "%~f0" >nul 2>&1',
    ]

    try:
        fd, script_path = tempfile.mkstemp(prefix="m2i_update_", suffix=".cmd")
        with os.fdopen(fd, "w", encoding="utf-8", newline="\r\n") as fh:
            fh.write("\n".join(script_lines) + "\n")
        creation_flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0) if sys.platform == "win32" else 0
        subprocess.Popen(["cmd.exe", "/c", script_path], cwd=str(root), creationflags=creation_flags)
        return True, "已启动更新助手，即将退出并拉取更新后重启。"
    except OSError as exc:
        return False, f"启动更新助手失败：{exc}"
