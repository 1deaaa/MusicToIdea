"""Music2Idea 本地实时会话发现与轻量 HTTP 桥接客户端（零第三方依赖）。

发现机制：
- GUI 启动本地 `MidiEditorHttpServer` 后，会将端口、本地访问 Token、PID 与工作目录
  原子写入 `<repo_root>/.music2idea/session.json`；
- CLI (`m2i`) 优先探测活跃的 GUI 会话（直接读取内存中的实时文档、钢琴窗选区与播放头，
  并可推送高亮/草稿轨指令）；
- 若 GUI 未启动或指定了 `--file`，则无感退化为离线直读 `.mid` 模式。
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

SESSION_DIR_NAME = ".music2idea"
SESSION_FILE_NAME = "session.json"
LIVE_CONTEXT_FILE_NAME = "live_context.json"


def default_repo_root() -> Path:
    """定位 Music2Idea 仓库根目录。"""
    return Path(__file__).resolve().parent.parent.parent


def get_session_dir(repo_root: Optional[Path] = None) -> Path:
    root = Path(repo_root) if repo_root else default_repo_root()
    return root / SESSION_DIR_NAME


def get_session_file(repo_root: Optional[Path] = None) -> Path:
    return get_session_dir(repo_root) / SESSION_FILE_NAME


def get_live_context_file(repo_root: Optional[Path] = None) -> Path:
    return get_session_dir(repo_root) / LIVE_CONTEXT_FILE_NAME


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    """原子写入 JSON，避免外部 Agent 在并发读取时读到半截文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


@dataclass(frozen=True)
class LiveSessionInfo:
    """已发现的活跃 GUI 本地服务连接信息。"""

    base_url: str
    token: str
    pid: int
    repo_root: str
    session_file: Path


class LiveSessionClient:
    """面向 Music2Idea 本地微 HTTP 服务的极简客户端。"""

    def __init__(self, info: LiveSessionInfo, *, timeout_sec: float = 2.0) -> None:
        self.info = info
        self.timeout_sec = timeout_sec

    def _request(self, method: str, route: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        sep = "&" if "?" in route else "?"
        url = f"{self.info.base_url}{route}{sep}token={urllib.parse.quote(self.info.token)}"
        data: Optional[bytes] = None
        headers = {
            "X-Editor-Token": self.info.token,
            "Accept": "application/json",
        }
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}

    def ping(self) -> bool:
        try:
            data = self._request("GET", "/api/ui-context")
            return isinstance(data, dict) and bool(data.get("ok", True))
        except Exception:
            return False

    def get_ui_context(self, *, snapshot_id: Optional[str] = None) -> Dict[str, Any]:
        route = "/api/ui-context"
        if snapshot_id:
            route += f"?snapshot_id={urllib.parse.quote(snapshot_id)}"
        return self._request("GET", route)

    def get_bootstrap(self) -> Dict[str, Any]:
        return self._request("GET", "/api/bootstrap?compact=1")

    def get_draft(self, preview_id: str = "") -> Dict[str, Any]:
        return self._request("GET", "/api/draft?" + urllib.parse.urlencode({"id": preview_id}))

    def send_ui_command(self, action: str, params: Dict[str, Any]) -> Dict[str, Any]:
        return self._request("POST", "/api/ui-command", {"action": action, "params": params})


def discover_live_session(
    *,
    repo_root: Optional[Path] = None,
    session_file: Optional[Path] = None,
) -> Optional[LiveSessionClient]:
    """探测并验证当前是否有运行中的 Music2Idea 钢琴窗会话。"""
    candidates = []
    if session_file is not None:
        candidates.append(Path(session_file))
    env_path = os.environ.get("M2I_SESSION_FILE", "").strip()
    if env_path:
        candidates.append(Path(env_path))
    candidates.append(get_session_file(repo_root))

    seen = set()
    for cand in candidates:
        resolved = cand.resolve()
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        try:
            data = json.loads(resolved.read_text(encoding="utf-8"))
            base_url = str(data.get("base_url") or "").rstrip("/")
            token = str(data.get("token") or "")
            if not base_url or not token:
                continue
            info = LiveSessionInfo(
                base_url=base_url,
                token=token,
                pid=int(data.get("pid") or 0),
                repo_root=str(data.get("repo_root") or ""),
                session_file=resolved,
            )
            client = LiveSessionClient(info)
            if client.ping():
                return client
        except Exception:
            continue
    return None
