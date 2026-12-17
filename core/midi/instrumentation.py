"""按本次任务的配器意图约束转谱。鼓组独立于 128 个旋律音色。"""
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import mido

DRUMS = 128
GM_NAMES = (
    "三角钢琴", "明亮钢琴", "电三角钢琴", "酒吧钢琴", "经典电钢 1", "合唱电钢 2", "羽管键琴", "击弦古钢琴",
    "钢片琴", "钟琴", "八音盒", "颤音琴", "马林巴", "木琴", "管钟", "扬琴",
    "爵士风琴", "打击风琴", "摇滚风琴", "教堂管风琴", "簧风琴", "手风琴", "口琴", "探戈手风琴",
    "古典尼龙吉他", "民谣钢弦吉他", "爵士电吉他", "清音电吉他", "闷音电吉他", "过载电吉他", "失真电吉他", "吉他泛音",
    "原声低音提琴", "指弹电贝斯", "拨片电贝斯", "无品贝斯", "击弦贝斯 1", "击弦贝斯 2", "合成贝斯 1", "合成贝斯 2",
    "小提琴", "中提琴", "大提琴", "低音提琴", "弦乐震音", "弦乐拨奏", "交响竖琴", "定音鼓",
    "弦乐合奏 1", "慢弦乐合奏 2", "合成弦乐 1", "合成弦乐 2", "人声合唱 Aahs", "人声吟唱 Oohs", "合成人声", "管弦齐奏重音",
    "小号", "长号", "大号", "弱音小号", "圆号", "铜管合奏组", "合成铜管 1", "合成铜管 2",
    "高音萨克斯", "中音萨克斯", "次中音萨克斯", "上低音萨克斯", "双簧管", "英国管", "巴松管（大管）", "单簧管",
    "短笛", "长笛", "竖笛", "排箫", "吹瓶", "尺八", "口哨", "陶笛",
    "方波主音", "锯齿主音", "蒸汽风琴主音", "金属主音", "电吉他主音", "人声主音", "五度主音", "贝斯主音",
    "梦幻铺底 Pad", "温暖铺底 Pad", "复音合成 Pad", "合唱铺底 Pad", "弓弦铺底 Pad", "金属铺底 Pad", "光环铺底 Pad", "扫频铺底 Pad",
    "雨声特效", "电影氛围音", "水晶特效", "大气氛围", "明亮特效", "精灵特效", "回声特效", "科幻特效",
    "西塔琴", "班卓琴", "三味线", "古筝 / Koto", "卡林巴琴", "风笛", "民间提琴", "唢呐 / 芦笛",
    "叮当铃", "阿戈戈铃", "钢鼓", "木鱼", "太鼓", "旋律通鼓", "合成鼓", "反向镲",
    "吉他擦弦声", "呼吸声", "海浪声", "鸟鸣声", "电话铃声", "直升机声", "掌声", "枪声",
    "标准鼓组",
)

FAMILIES = {
    "钢琴与电钢": range(8), "吉他": range(24, 32), "贝斯": range(32, 40),
    "鼓组": (DRUMS,), "人声": (52, 53, 54), "风琴与手风琴": range(16, 24),
    "弦乐": (*range(40, 47), *range(48, 52)), "管乐": range(56, 80),
    "打击乐": (*range(8, 16), 47, *range(112, 120)),
    "合成器": (55, *range(80, 96)), "民族乐器": range(104, 112),
    "效果音与特效": (*range(96, 104), *range(120, 128)),
}

# 在模型合并相邻音色时还原用户选择。避免把不同声部的管乐或鼓组互相替代。
RELATED = (
    range(6), (6, 7), range(16, 21), (21, 23), range(24, 32), range(32, 40),
    (40, 41, 42, 43, 44, 45, 48, 49, 50, 51), (52, 53, 54), (56, 59),
    (61, 62, 63), range(64, 68), range(72, 80), range(80, 88), range(88, 96),
)


@dataclass(frozen=True)
class Palette:
    mode: str = "auto"
    selected: tuple = ()
    allow_others: bool = False

    def __post_init__(self):
        if self.mode not in ("auto", "family", "exact"):
            raise ValueError("未知配器模式")
        if self.mode == "auto":
            if self.selected or self.allow_others:
                raise ValueError("自动模式无需指定乐器")
            return
        if not self.selected or (self.mode == "exact" and self.allow_others):
            raise ValueError("请选择配器，具体乐器模式仅允许已选音色")
        valid = FAMILIES if self.mode == "family" else range(DRUMS + 1)
        if any(item not in valid for item in self.selected):
            raise ValueError("无效的乐器选项")

    @property
    def programs(self):
        if self.mode == "family":
            return frozenset(p for key in self.selected for p in FAMILIES[key])
        return frozenset(self.selected)

    @property
    def summary(self):
        if self.mode == "auto":
            return "自动识别"
        if self.mode == "exact":
            return f"锁定 {len(self.selected)} 种乐器"
        return ("优先" if self.allow_others else "仅用") + f" {len(self.selected)} 类乐器"

    def target(self, program, vocal=False):
        allowed = self.programs
        if self.mode == "auto" or self.allow_others:
            return program
        if vocal and program != DRUMS:
            # 人声复刻可能借用萨克斯等乐器音色，按来源还原人声。
            voices = allowed.intersection(FAMILIES["人声"])
            if voices:
                return program if program in voices else min(voices)
            if self.mode == "family":
                return None
        if program in allowed:
            return program
        if self.mode == "exact":
            for group in RELATED:
                if program in group:
                    return min(allowed.intersection(group), key=lambda p: (abs(p - program), p), default=None)
        return None


def resolve_groups(tracks, choice, groups):
    """还原各模型用组首编号代表的 GM 音色，先于通用的同族回退。"""
    if choice.mode == "auto" or choice.allow_others:
        return
    allowed = choice.programs
    targets = {}
    for group in groups:
        matches = [p for p in group if p in allowed]
        if matches:
            targets[group[0]] = matches[0]
    for track in tracks:
        if not track.is_drum and track.program not in allowed and track.program in targets:
            track.program = targets[track.program]
            track.name = GM_NAMES[track.program]


@contextmanager
def score_directory(destination, choice):
    """严格模式的原始谱只供复核，取消任务或遇到异常时不留下未约束的分轨。"""
    if choice.mode == "auto" or choice.allow_others:
        yield destination
    else:
        with TemporaryDirectory(prefix="m2i-score-") as folder:
            yield Path(folder)


def apply_palette(files: list[Path], choice: Palette, log, destination: Path):
    """合谱复核完成后再处理自产的单音色分轨，保留原始速度、控制器和复核事件。"""
    if choice.mode == "auto" or choice.allow_others:
        return files
    outputs = []
    for path in files:
        if path.suffix.lower() not in (".mid", ".midi"):
            outputs.append(path)
            continue
        midi = mido.MidiFile(path)
        kept = [midi.tracks[0]]
        changed = omitted = 0
        for track in midi.tracks[1:]:
            pc = next((m for m in track if m.type == "program_change"), None)
            if pc is None:
                kept.append(track)
                continue
            program = DRUMS if pc.channel == 9 else pc.program
            target = choice.target(program, "vocal" in track.name.lower())
            if target is None:
                omitted += sum(m.type == "note_on" and m.velocity > 0 for m in track)
                continue
            if program != target:
                pc.program = target
                track.name = GM_NAMES[target].encode("utf8").decode("latin1")
                changed += 1
            kept.append(track)
        log(f"    [配器] {path.name} 调整 {changed} 轨，排除 {omitted} 个音符")
        if not any(m.type == "note_on" and m.velocity > 0 for t in kept[1:] for m in t):
            log("    [配器] 未保留有效音符，跳过此文件。可增加配器或允许其他乐器出现。")
            continue
        midi.tracks = kept
        target_path = destination / path.name
        with NamedTemporaryFile(dir=destination, delete=False) as f:
            tmp = Path(f.name)
        try:
            midi.save(tmp)
            tmp.replace(target_path)
            outputs.append(target_path)
        finally:
            tmp.unlink(missing_ok=True)
    return outputs
