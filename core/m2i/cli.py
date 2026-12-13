"""Music2Idea (`m2i`) 主命令行入口（自动发现 commands/ 插件，零中央耦合）。"""

from __future__ import annotations

import argparse
import importlib
import json
import pkgutil
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from core.m2i import __version__
from core.m2i.registry import REGISTRY, CommandContext, CommandResult
from core.m2i.session import default_repo_root

_COMMANDS_LOADED = False


class _CommandParser(argparse.ArgumentParser):
    """让参数错误与业务校验共用结构化错误出口。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, allow_abbrev=False, **kwargs)

    def error(self, message):
        raise ValueError(f"{self.prog} 参数错误，{message}。请用 {self.prog} --help 查看用法。")



def load_builtin_commands() -> None:
    """自动扫描并导入 `core.m2i.commands` 下的所有子命令模块。"""
    global _COMMANDS_LOADED
    if _COMMANDS_LOADED:
        return
    import core.m2i.commands as commands_pkg

    for mod_info in pkgutil.iter_modules(commands_pkg.__path__):
        if mod_info.name.startswith("_"):
            continue
        importlib.import_module(f"core.m2i.commands.{mod_info.name}")
    _COMMANDS_LOADED = True


def build_parser() -> argparse.ArgumentParser:
    """根据已注册的 CommandSpec 动态构建完整 CLI 参数解析器。"""
    load_builtin_commands()
    parser = _CommandParser(
        prog="m2i",
        description="Music2Idea CLI — 面向 AI Agent 与音乐创作者的确定性读谱、实时钢琴窗桥接与工程管理工具",
    )
    parser.add_argument("--version", action="version", version=f"Music2Idea (m2i) {__version__}")
    parser.add_argument("--json", action="store_true", dest="as_json", help="输出结构化 JSON（供脚本/程序消费）")
    parser.add_argument("-f", "--file", dest="file_override", default=None, help="显式指定离线 .mid 文件路径（跳过实时钢琴窗会话）")
    parser.add_argument("--session-file", dest="session_file", default=None, help="自定义 session.json 路径（测试或高级多开场景）")

    subparsers = parser.add_subparsers(dest="command", metavar="<command>")
    for spec in REGISTRY.all_specs():
        sub = subparsers.add_parser(
            spec.name,
            aliases=list(spec.aliases),
            help=spec.summary,
            description=spec.summary,
        )
        # 允许全局参数写在子命令之后（对 Agent 极其友好：`m2i harmony --bars 1-8 --json`）
        sub.add_argument("--json", action="store_true", dest="sub_as_json", help="以 JSON 格式输出结果")
        sub.add_argument("-f", "--file", dest="sub_file_override", default=None, help="显式指定离线 .mid 文件路径")
        sub.add_argument("--session-file", dest="sub_session_file", default=None, help="自定义 session.json 路径")
        if spec.configure_parser is not None:
            spec.configure_parser(sub)
        sub.set_defaults(_spec=spec)
    return parser


def run_cli(argv: Optional[Sequence[str]] = None, *, repo_root: Optional[Path] = None) -> CommandResult:
    """以编程方式执行 m2i 命令并返回结构化 `CommandResult`（方便单测与未来 MCP 复用）。"""
    parser = build_parser()
    try:
        ns = parser.parse_args(list(argv) if argv is not None else None)
    except ValueError as exc:
        return CommandResult(ok=False, exit_code=2, error=str(exc))
    spec = getattr(ns, "_spec", None)
    if spec is None:
        return CommandResult(ok=True, text=parser.format_help(), data={"commands": [s.name for s in REGISTRY.all_specs()]})

    as_json = bool(getattr(ns, "as_json", False) or getattr(ns, "sub_as_json", False))
    file_raw = getattr(ns, "sub_file_override", None) or getattr(ns, "file_override", None)
    sess_raw = getattr(ns, "sub_session_file", None) or getattr(ns, "session_file", None)

    ctx = CommandContext(
        cwd=Path.cwd(),
        repo_root=Path(repo_root) if repo_root else default_repo_root(),
        as_json=as_json,
        file_override=Path(file_raw) if file_raw else None,
        session_file=Path(sess_raw) if sess_raw else None,
    )
    try:
        return spec.handler(ctx, ns)
    except Exception as exc:
        return CommandResult(ok=False, error=str(exc), exit_code=1)


def main(argv: Optional[Sequence[str]] = None) -> int:
    # 确保 Windows 终端 UTF-8 输出不乱码
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    args_list: List[str] = list(sys.argv[1:] if argv is None else argv)
    as_json = "--json" in args_list
    result = run_cli(args_list)

    if as_json:
        payload = {"ok": result.ok, "data": result.data}
        if not result.ok:
            payload["error"] = result.error
        print(json.dumps(payload, ensure_ascii=False, separators=(",",":")))
    else:
        if result.ok:
            if result.text:
                print(result.text)
        else:
            print(f"[m2i 错误] {result.error}", file=sys.stderr)
    return int(result.exit_code)
