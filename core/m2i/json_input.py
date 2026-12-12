"""统一读取智能体的结构化输入，避免 Windows 批处理层剥掉双引号。"""

import json
import sys
from pathlib import Path


def read_json_input(spec: str, option: str):
    if spec == "-":
        if sys.stdin is None or sys.stdin.isatty():
            raise ValueError(f"请通过管道向 {option} - 传入 JSON。")
        stream = getattr(sys.stdin, "buffer", sys.stdin)
        payload = stream.read()
    elif spec.lstrip().startswith(("[", "{")):
        payload = spec
    else:
        path = Path(spec).expanduser()
        if not path.is_file():
            raise ValueError(f"{option} 需要有效的 JSON 文件、数组或标准输入 -。")
        payload = path.read_bytes()
    try:
        return json.loads(payload)
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError(
            f"{option} 的 JSON 解析失败。PowerShell 请用单引号包住 JSON，"
            f"通过管道传给命令的 {option} -，或指定 UTF-8 文件。详情 {exc}"
        ) from exc
