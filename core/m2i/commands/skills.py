"""从项目中的技能卡读取索引，避免在引导和命令行维护两份清单。"""
from core.m2i.registry import CommandResult, register_command


def configure(parser):
    parser.add_argument("--all", action="store_true", help="同时列出社区乐理与编曲技能")
    parser.add_argument("--find", help="按名称或用途关键词过滤")


@register_command("skills", summary="列出本地专有技能、用途和文件位置，无需打开乐谱",
                  category="01_context", configure_parser=configure)
def handle(ctx, args):
    folder = ctx.repo_root / "skills"
    if not folder.is_dir():
        raise ValueError("找不到项目的 skills 文件夹，请检查安装目录")
    rows = []
    for path in sorted(folder.glob("*/SKILL.md")):
        name = path.parent.name
        if not args.all and not name.startswith("m2i-"):
            continue
        header = path.read_text(encoding="utf-8-sig").split("---", 2)
        lines = header[1].splitlines() if len(header) == 3 else []
        detail = next((s.partition(":")[2].strip() for s in lines if s.startswith("description:")), "")
        if args.find and args.find.casefold() not in f"{name} {detail}".casefold():
            continue
        rows.append(dict(name=name, description=detail, path=path.relative_to(ctx.repo_root).as_posix()))
    return CommandResult(data=dict(count=len(rows), skills=rows),
                         text="\n".join(f"{r['path']}  {r['description']}" for r in rows) or "未找到匹配的技能")
