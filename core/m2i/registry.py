"""声明式 CLI 命令注册中心（支持自动发现、零耦合增删命令与统一输出契约）。

设计目标：
- 每个子命令作为一个独立模块存放在 `core/m2i/commands/` 下，通过 `@register_command` 自注册；
- 新增、修改或删除功能只需改动对应单文件，无需修改中央路由代码；
- 统一的 `CommandResult` 契约同时支撑面向人类/LLM 的紧凑文本输出与 `--json` 机器可读输出，
  并天然兼容未来一键映射为 MCP Tool Schema。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


@dataclass
class CommandContext:
    """单次 CLI 调用的共享运行上下文。"""

    cwd: Path
    repo_root: Path
    as_json: bool = False
    file_override: Optional[Path] = None
    session_file: Optional[Path] = None


@dataclass
class CommandResult:
    """统一命令执行结果（同时携带结构化数据与面向 LLM/人类的简洁文本视图）。"""

    ok: bool = True
    data: Dict[str, Any] = field(default_factory=dict)
    text: str = ""
    exit_code: int = 0
    error: str = ""


ConfigureParserFn = Callable[[argparse.ArgumentParser], None]
HandlerFn = Callable[[CommandContext, argparse.Namespace], CommandResult]


@dataclass(frozen=True)
class CommandSpec:
    """子命令声明元信息。"""

    name: str
    summary: str
    category: str
    handler: HandlerFn
    configure_parser: Optional[ConfigureParserFn] = None
    aliases: tuple[str, ...] = ()


class CommandRegistry:
    """全局子命令注册表。"""

    def __init__(self) -> None:
        self._specs: Dict[str, CommandSpec] = {}

    def register(self, spec: CommandSpec) -> CommandSpec:
        if spec.name in self._specs:
            raise ValueError(f"重复注册的 m2i 命令: {spec.name}")
        self._specs[spec.name] = spec
        return spec

    def get(self, name: str) -> Optional[CommandSpec]:
        return self._specs.get(name)

    def all_specs(self) -> List[CommandSpec]:
        return sorted(self._specs.values(), key=lambda s: (s.category, s.name))

    def clear(self) -> None:
        self._specs.clear()


REGISTRY = CommandRegistry()


def register_command(
    name: str,
    *,
    summary: str,
    category: str = "general",
    configure_parser: Optional[ConfigureParserFn] = None,
    aliases: tuple[str, ...] = (),
) -> Callable[[HandlerFn], HandlerFn]:
    """装饰器：将处理函数注册为 m2i 子命令。"""

    def _decorator(fn: HandlerFn) -> HandlerFn:
        REGISTRY.register(
            CommandSpec(
                name=name,
                summary=summary,
                category=category,
                handler=fn,
                configure_parser=configure_parser,
                aliases=aliases,
            )
        )
        return fn

    return _decorator
