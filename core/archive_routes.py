"""源码包线路选择。版本和文件树只从项目上游读取，下载加速站不参与决定版本。"""

from __future__ import annotations

import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from urllib.parse import quote

import requests

from core.network_routes import probe_route_metrics

PROJECT = "1deaaa/MusicToIdea"
REPO = f"https://github.com/{PROJECT}"
GITEE_PROJECT = "aideaaa/audio-separation"
GITEE_REPO = f"https://gitee.com/{GITEE_PROJECT}"
MIRRORS = ("gh-proxy.com", "ghproxy.net")
OFFICIAL = "GitHub 官方源"
_SHA = re.compile("[0-9a-f]{40}")


@dataclass(frozen=True)
class Version:
    revision: str
    tree: str = ""


def _commit(url: str, timeout: float) -> Version | None:
    try:
        with requests.get(url, timeout=timeout, allow_redirects=False) as response:
            if response.status_code == 200:
                obj = response.json()
                sha, tree = obj["sha"], obj["commit"]["tree"]["sha"]
                if _SHA.fullmatch(sha) and _SHA.fullmatch(tree):
                    return Version(sha, tree)
    except (requests.RequestException, KeyError, ValueError, TypeError):
        pass
    return None


def _feed_head(ref: str, timeout: float) -> str | None:
    try:
        with requests.get(f"{REPO}/commits/{ref}.atom", timeout=timeout, allow_redirects=False) as response:
            if response.status_code != 200:
                return None
            match = re.search(r"<id>tag:github.com,2008:Grit::Commit/([0-9a-f]{40})</id>", response.text)
    except requests.RequestException:
        return None
    return match[1] if match else None


def _gitee_upgrade(ref: str, current: str, timeout: float) -> Version | None:
    """官方不可达时，只接受项目国内仓库能证明包含本地版本的新提交，避免滞后镜像降级。"""
    url = f"https://gitee.com/api/v5/repos/{GITEE_PROJECT}/commits?sha={ref}&per_page=100"
    try:
        with requests.get(url, timeout=timeout, allow_redirects=False) as response:
            if response.status_code != 200:
                return None
            history = response.json()
        head = history[0]
        sha, tree = head["sha"], head["commit"]["tree"]["sha"]
        if sha == current or not _SHA.fullmatch(sha) or not _SHA.fullmatch(tree):
            return None
        if any(entry["sha"] == current for entry in history[1:]):
            return Version(sha, tree)
    except (requests.RequestException, IndexError, KeyError, ValueError, TypeError):
        pass
    return None


def latest(branch: str, timeout: float, *, allow_gitee: bool, current: str) -> Version | None:
    ref = quote(branch, safe="")
    head = _commit(f"https://api.github.com/repos/{PROJECT}/commits/{ref}", timeout)
    if head:
        return head

    # API 限流时用官方订阅确定提交，只有相同提交才可借用 Gitee 的文件树。
    sha = _feed_head(ref, timeout)
    if not sha:
        if allow_gitee and current:
            return _gitee_upgrade(ref, current, timeout)
        return None
    if allow_gitee and sha != current:
        mirror = _commit(f"https://gitee.com/api/v5/repos/{GITEE_PROJECT}/commits/{sha}", timeout)
        if mirror and mirror.revision == sha:
            return mirror
    return Version(sha)


def candidates(branch: str, version: Version | None, timeout: float, *,
               preference: str, locked: bool) -> list[tuple[str, str]]:
    ref = version.revision if version else "refs/heads/" + quote(branch, safe="/")
    direct = (OFFICIAL, f"https://codeload.github.com/{PROJECT}/zip/{ref}")
    if locked or not version or not version.tree:
        return [direct]
    mirrors = [(host, f"https://{host}/{REPO}/archive/{ref}.zip") for host in MIRRORS]
    routes = [direct, *mirrors] if preference == "auto" else mirrors

    # 用真实源码包采样。估算小包总耗时，避免只凭首包速度选中传输很慢的线路。
    def cost(route: tuple[str, str]) -> float:
        metrics = probe_route_metrics(route[1], min(timeout, 4.0), 131072,
                                      signature=b"PK\x03\x04", allow_redirects=False)
        if not metrics["reachable"] or metrics["sample_bytes"] < 32768 or not metrics["speed_bps"]:
            return float("inf")
        return metrics["ttfb_s"] + (3 << 20) / metrics["speed_bps"]

    with ThreadPoolExecutor(max_workers=len(routes)) as pool:
        costs = dict(zip(routes, pool.map(cost, routes)))
    ordered = sorted(routes, key=costs.get)
    if preference == "github":
        return [direct, *ordered]
    if preference == "gitee":
        # 仅把测速成功的镜像提前，未通过采样的线路留在最后兜底。
        ordered.insert(sum(costs[route] < float("inf") for route in ordered), direct)
    return ordered


def tree_id(files: dict[str, bytes]) -> str:
    """按 Git 的树对象格式核对镜像内容，不需要本机 Git。项目源码均为普通文件。"""
    def object_id(kind: bytes, content: bytes) -> bytes:
        header = kind + b" " + str(len(content)).encode() + b"\0"
        return hashlib.sha1(header + content).digest()

    # 目录按带尾斜杠的字节序排序，但写入树对象时不带斜杠。
    directories = {"": {}}
    for path, content in files.items():
        folder, _, name = path.rpartition("/")
        directories.setdefault(folder, {})[name.encode()] = object_id(b"blob", content)
        while folder:
            parent = folder.rpartition("/")[0]
            if parent in directories:
                break
            directories[parent] = {}
            folder = parent
    for folder in sorted(directories, reverse=True):
        body = b"".join(
            (b"40000 " if name.endswith(b"/") else b"100644 ") + name.rstrip(b"/") + b"\0" + digest
            for name, digest in sorted(directories[folder].items())
        )
        digest = object_id(b"tree", body)
        if folder:
            parent, _, name = folder.rpartition("/")
            directories[parent][name.encode() + b"/"] = digest
    return digest.hex()
