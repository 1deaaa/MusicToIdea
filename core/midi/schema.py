"""引擎无关的统一 MIDI 中间表示（Canonical IR）与导出策略定义。

所有底层转谱引擎（Transkun V2 / ADTOF / GAME / MuScriptor 及未来新 SOTA）
只需输出以原始音频零点（t=0.0s）为基准的物理秒数事件，后续踏板融合、力度恢复、
瞬态精修与标准 SMF Type-1 导出均由共享管线统一完成，避免多轨失步与重复逻辑。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class CanonicalNote:
    """单音符统一事件（时间单位：相对原音频起点的物理秒数）。"""

    pitch: int
    start: float
    end: float
    velocity: int = 80


@dataclass
class CanonicalCC:
    """连续控制器事件（如 CC64 延音踏板，时间单位：物理秒数）。"""

    number: int
    value: int
    time: float


@dataclass
class CanonicalTrack:
    """单音轨统一中间表示。"""

    name: str
    program: int = 0
    is_drum: bool = False
    notes: List[CanonicalNote] = field(default_factory=list)
    control_changes: List[CanonicalCC] = field(default_factory=list)
    has_native_velocity: bool = False
    source_engine: str = ""
    role: str = "other"
    default_muted: bool = False
    aux_reason: str = ""
    pitch_bends: List[Tuple[float, int]] = field(default_factory=list)


@dataclass(frozen=True)
class MasterTempoGrid:
    """整首曲目共享的全局主节拍网格（所有音轨与总谱严格复用同一份）。

    Attributes:
        bpm: 代表性的全局主速度（BPM，已规避半拍/倍拍误判）。
        beats_per_bar: 每小节拍数（默认 4，对应 4/4 拍）。
        first_downbeat: 首个强拍参考时刻（秒，仅作元信息记录，不隐式平移音轨）。
        steady: True 表示采用单一恒定 set_tempo；False 表示启用平滑分段变速。
        tempo_changes: 分段变速点列表 [(time_sec, bpm), ...]；恒速模式下为空或单点。
        inlier_ratio: 原始拍点落在主恒速直线容差内的比例 [0, 1]。
        source: 拍速来源说明（如 "beat_this_steady" / "beat_this_dynamic" / "fallback"）。
    """

    bpm: float = 120.0
    beats_per_bar: int = 4
    first_downbeat: float = 0.0
    steady: bool = True
    tempo_changes: Tuple[Tuple[float, float], ...] = ()
    inlier_ratio: float = 0.0
    source: str = "fallback"
    meters: Tuple[Tuple[float, int, int], ...] = ()  # 四分音符位置、分子、分母


@dataclass(frozen=True)
class MidiExportOptions:
    """统一 MIDI 后处理与导出策略参数。"""

    piano_pedal_mode: str = "bake"  # "bake" | "preserve_cc64"
    tempo_mode: str = "steady"  # "steady" | "dynamic"
    recover_velocity: bool = True
    refine_coarse_onsets: bool = True
    ticks_per_beat: int = 480
