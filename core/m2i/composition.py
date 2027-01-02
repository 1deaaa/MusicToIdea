"""按绝对拍位汇集分次写出的乐句。各段独立存放，修订时仅替换对应输入。"""

from collections import defaultdict

from .operations import parse_note
from core.midi.schema import CanonicalTrack


def _note(row, grid):
    if not isinstance(row, list) and (
        not isinstance(row, dict) or not {"bar", "beat", "duration_beats"} <= row.keys()
    ):
        raise ValueError("请指定全局小节、拍位和四分音符时值")
    return parse_note(row, grid)


def assemble(parts, grid):
    result = {}
    plans = []
    for index, part in enumerate(parts, 1):
        label = f"第 {index} 份"
        if (not isinstance(part, dict) or part.keys()-{"tracks", "plan"}
                or not isinstance(part.get("tracks"), list) or not part["tracks"]):
            raise ValueError(f"{label} 需要非空 tracks 数组，可附 plan")
        plan = part.get("plan", "")
        if not isinstance(plan, str):
            raise ValueError(f"{label} plan 应为文本")
        plans.append(plan)
        names = set()
        for item in part["tracks"]:
            if not isinstance(item, dict) or item.keys()-{"name", "program", "drum", "notes"}:
                raise ValueError(f"{label} 每轨仅支持 name、program、drum、notes")
            name = item.get("name")
            if not isinstance(name, str) or not name.strip() or name in names:
                raise ValueError(f"{label} 轨名必须非空且不重复")
            names.add(name)
            if not isinstance(item.get("notes"), list) or not item["notes"]:
                raise ValueError(f"{label} {name} 需要非空 notes，休止整段可略去该轨")
            target = result.setdefault(name, CanonicalTrack(name))
            program = item.get("program", target.program)
            drum = item.get("drum", target.is_drum)
            if type(program) is not int or not 0 <= program <= 127 or type(drum) is not bool:
                raise ValueError(f"{label} {name} 的 program 应为 0–127 整数，drum 应为布尔值")
            if target.notes and (target.program, target.is_drum) != (program, drum):
                raise ValueError(f"{label} {name} 与前段音色或鼓组设置冲突")
            target.program, target.is_drum = program, drum
            for j, row in enumerate(item["notes"], 1):
                try:
                    target.notes.append(_note(row, grid))
                except ValueError as exc:
                    raise ValueError(f"{label} {name} 第 {j} 音：{exc}") from exc
    for track in result.values():
        track.notes.sort(key=lambda n: (n.start, n.pitch))
        tails = defaultdict(float)
        for n in track.notes:
            if n.start < tails[n.pitch]-1e-7:
                raise ValueError(f"{track.name} 音高 {n.pitch} 在 {n.start:.4f} 秒同键重叠，请检查重复段和音尾")
            tails[n.pitch] = n.end
    return list(result.values()), plans
