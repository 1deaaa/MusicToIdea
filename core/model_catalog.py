"""模型目录、本地就绪度检测、完整性校验与 audio-separator 注册表管理。"""

from __future__ import annotations

import json
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# 123 网盘分流地址（兼容国内小白一键手动导入）
NETDISK_URL = "https://www.123865.com/s/fuDMjv-gp05d"


@dataclass(frozen=True)
class ModelSpec:
    """单个开源音频分离模型的元数据与多线路下载定义。"""

    model_id: str
    short_name: str
    display_name: str
    role_summary: str
    filename: str
    yaml_filename: str
    registration_name: str
    size_bytes: int
    min_size_bytes: int
    metrics_badge: str
    cn_urls: Tuple[str, ...]
    global_urls: Tuple[str, ...]
    upstream_repo: str
    default_overlap: int = 4

    @property
    def size_mb_text(self) -> str:
        """返回人类可读的文件体积估算文本（MiB）。"""
        return f"{self.size_bytes / (1024 * 1024):.1f} MB"


@dataclass(frozen=True)
class WorkflowModeSpec:
    """工作流模式定义，用于界面展示、所需模型门控与流程图渲染。"""

    mode_id: str
    title: str
    subtitle: str
    badge: str
    description: str
    required_models: Tuple[str, ...]
    supports_hybrid_strategy: bool = False
    supports_pure_vocal_skip: bool = False
    supports_accompaniment_merge: bool = False


@dataclass(frozen=True)
class ModelStatus:
    """本地模型文件的就绪状态快照。"""

    spec: ModelSpec
    ckpt_exists: bool
    ckpt_valid: bool
    yaml_exists: bool
    ckpt_size: int
    reason: str
    ckpt_path: Path
    yaml_path: Path

    @property
    def is_ready(self) -> bool:
        """模型权重与配置文件同时有效时返回 True。"""
        return self.ckpt_valid and self.yaml_exists


# 三款专业开源音频分离模型目录
MODEL_SPECS: Dict[str, ModelSpec] = {
    "leap_xe": ModelSpec(
        model_id="leap_xe",
        short_name="Leap Xe",
        display_name="人声与伴奏分离模型 (Leap Xe)",
        role_summary="将混合歌曲拆分为纯净人声与完整伴奏，高频保留完整、伴奏残留低。",
        filename="bs_leap_xe_voc.ckpt",
        yaml_filename="bs_roformer_leap_xe_voc_config.yaml",
        registration_name="Roformer Model: BS-Roformer-Leap-Xe-Vocals",
        size_bytes=267_796_851,
        min_size_bytes=240_000_000,
        metrics_badge="人声/伴奏 · 开源最强",
        cn_urls=(
            "https://hf-mirror.com/pcunwa/BS-Roformer-Leap/resolve/main/Xe/bs_leap_xe_voc.ckpt",
        ),
        global_urls=(
            "https://huggingface.co/pcunwa/BS-Roformer-Leap/resolve/main/Xe/bs_leap_xe_voc.ckpt",
        ),
        upstream_repo="pcunwa/BS-Roformer-Leap (Xe)",
        default_overlap=2,
    ),
    "sw_fixed": ModelSpec(
        model_id="sw_fixed",
        short_name="SW-Fixed",
        display_name="六轨全乐器分离模型 (SW-Fixed)",
        role_summary="同时从歌曲中分离出人声、贝斯、鼓组、吉他、钢琴及其他伴奏共 6 条音轨。",
        filename="BS-Rofo-SW-Fixed.ckpt",
        yaml_filename="BS-Rofo-SW-Fixed-roformer.yaml",
        registration_name="Roformer Model: BS-Rofo-SW-Fixed",
        size_bytes=699_412_152,
        min_size_bytes=600_000_000,
        metrics_badge="6 轨乐器 · 开源最强",
        cn_urls=(
            "https://hf-mirror.com/FractalSurfer/BS-RoFormer-SW-6stem/resolve/main/BS-Rofo-SW-Fixed.ckpt",
            "https://hf-mirror.com/enerjazzer/BS-ROFO-SW-Fixed/resolve/main/BS-Rofo-SW-Fixed.ckpt",
        ),
        global_urls=(
            "https://huggingface.co/FractalSurfer/BS-RoFormer-SW-6stem/resolve/main/BS-Rofo-SW-Fixed.ckpt",
            "https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed/resolve/main/BS-Rofo-SW-Fixed.ckpt",
        ),
        upstream_repo="FractalSurfer/BS-RoFormer-SW-6stem",
        default_overlap=4,
    ),
    "karaoke_anvuew": ModelSpec(
        model_id="karaoke_anvuew",
        short_name="Karaoke Anvuew",
        display_name="主唱与和声分离模型 (Karaoke Anvuew)",
        role_summary="将包含混唱的人声进一步拆分为单独的主唱干声与和声/伴唱轨，过渡自然。",
        filename="karaoke_bs_roformer_anvuew.ckpt",
        yaml_filename="karaoke_bs_roformer_anvuew_config.yaml",
        registration_name="Roformer Model: BS-Roformer-Karaoke-Anvuew",
        size_bytes=204_486_925,
        min_size_bytes=180_000_000,
        metrics_badge="主唱/和声 · 开源最强",
        cn_urls=(
            "https://hf-mirror.com/anvuew/karaoke_bs_roformer/resolve/main/karaoke_bs_roformer_anvuew.ckpt",
        ),
        global_urls=(
            "https://huggingface.co/anvuew/karaoke_bs_roformer/resolve/main/karaoke_bs_roformer_anvuew.ckpt",
        ),
        upstream_repo="anvuew/karaoke_bs_roformer",
        default_overlap=4,
    ),
}

MODEL_ORDER: Tuple[str, ...] = ("leap_xe", "sw_fixed", "karaoke_anvuew")


# 五种分层工作流模式
WORKFLOW_MODES: Dict[str, WorkflowModeSpec] = {
    "vocal_inst": WorkflowModeSpec(
        mode_id="vocal_inst",
        title="人声与伴奏分离",
        subtitle="输出：人声、伴奏（速度快，适合消音伴奏或干声提取）",
        badge="2 轨 · 开源最强",
        description="直接使用 Leap Xe 将整首歌曲拆分为纯净人声与完整伴奏两条音轨。",
        required_models=("leap_xe",),
    ),
    "six_stem_direct": WorkflowModeSpec(
        mode_id="six_stem_direct",
        title="六轨分轨（单模型直出）",
        subtitle="输出：人声、贝斯、鼓组、吉他、钢琴、其他（可选合并纯伴奏）",
        badge="6 轨 · 乐器开源最强",
        description="单次推理同时分离出人声、贝斯、鼓组、吉他、钢琴和其他共 6 条音轨，支持自动合并纯伴奏。",
        required_models=("sw_fixed",),
        supports_accompaniment_merge=True,
    ),
    "six_stem_hybrid": WorkflowModeSpec(
        mode_id="six_stem_hybrid",
        title="六轨分轨（高质量混合）",
        subtitle="组合输出：高纯度人声/伴奏 + 贝斯、鼓组、吉他、钢琴、其他",
        badge="全 6 轨开源最强 · 推荐",
        description=(
            "以人声模型输出高质量人声与总伴奏，以六轨模型输出贝斯、鼓组、吉他、钢琴和其他共 5 轨乐器。"
            "默认“并行取优”避免频谱空洞；若人声漏进乐器较多，可改选“先去人声再分轨”。"
        ),
        required_models=("leap_xe", "sw_fixed"),
        supports_hybrid_strategy=True,
    ),
    "lead_backing": WorkflowModeSpec(
        mode_id="lead_backing",
        title="主唱与和声分离",
        subtitle="输出：总人声、主唱干声、和声伴唱、纯伴奏",
        badge="人声细拆 · 开源最强",
        description=(
            "默认先从歌曲提取人声，再拆为主唱干声与和声/伴唱；"
            "若输入文件本身已是纯人声，可勾选下方选项跳过伴奏提取直接拆。"
        ),
        required_models=("leap_xe", "karaoke_anvuew"),
        supports_pure_vocal_skip=True,
    ),
    "full_flagship": WorkflowModeSpec(
        mode_id="full_flagship",
        title="全音轨完整拆解",
        subtitle="输出：总人声、主唱、和声、伴奏 + 贝斯、鼓组、吉他、钢琴、其他",
        badge="9 轨全输出 · 开源最强",
        description="一次运行全部 3 个模型，输出主唱、和声、总人声、伴奏与 5 种乐器共 9 条完整分轨，耗时最长，适合需要全部精细分轨时选用。",
        required_models=("leap_xe", "sw_fixed", "karaoke_anvuew"),
        supports_hybrid_strategy=True,
    ),
}

WORKFLOW_ORDER: Tuple[str, ...] = (
    "vocal_inst",
    "six_stem_direct",
    "six_stem_hybrid",
    "lead_backing",
    "full_flagship",
)


def validate_ckpt_file(path: str | Path, min_size_bytes: int = 1, require_zip: bool = True) -> Tuple[bool, str]:
    """校验模型权重文件是否存在、体积达标且具备合法 PyTorch/ZIP 容器结构。"""
    target = Path(path)
    if not target.is_file():
        return False, "文件不存在"

    try:
        size = target.stat().st_size
    except OSError as exc:
        return False, f"无法读取文件大小: {exc}"

    if size < min_size_bytes:
        return False, f"文件过小 ({size:,} 字节，预期至少 {min_size_bytes:,} 字节)，可能下载不完整"

    if require_zip:
        try:
            with zipfile.ZipFile(target, "r") as archive:
                if not archive.namelist():
                    return False, "模型压缩包内部条目为空"
        except Exception as exc:
            return False, f"权重文件结构损坏: {exc}"

    return True, "校验通过"


def get_model_status(model_id: str, models_dir: str | Path) -> ModelStatus:
    """检查指定模型在本地 models 目录中的完整就绪情况。"""
    spec = MODEL_SPECS[model_id]
    root = Path(models_dir)
    ckpt_path = root / spec.filename
    yaml_path = root / spec.yaml_filename

    ckpt_exists = ckpt_path.is_file()
    yaml_exists = yaml_path.is_file()
    ckpt_size = ckpt_path.stat().st_size if ckpt_exists else 0

    if not yaml_exists:
        return ModelStatus(
            spec=spec,
            ckpt_exists=ckpt_exists,
            ckpt_valid=False,
            yaml_exists=False,
            ckpt_size=ckpt_size,
            reason=f"缺少配置文件 {spec.yaml_filename}",
            ckpt_path=ckpt_path,
            yaml_path=yaml_path,
        )

    if not ckpt_exists:
        return ModelStatus(
            spec=spec,
            ckpt_exists=False,
            ckpt_valid=False,
            yaml_exists=True,
            ckpt_size=0,
            reason=f"尚未下载模型文件 ({spec.size_mb_text})",
            ckpt_path=ckpt_path,
            yaml_path=yaml_path,
        )

    ckpt_valid, reason = validate_ckpt_file(ckpt_path, min_size_bytes=spec.min_size_bytes, require_zip=True)
    return ModelStatus(
        spec=spec,
        ckpt_exists=True,
        ckpt_valid=ckpt_valid,
        yaml_exists=True,
        ckpt_size=ckpt_size,
        reason="已就绪" if ckpt_valid else reason,
        ckpt_path=ckpt_path,
        yaml_path=yaml_path,
    )


def get_all_model_statuses(models_dir: str | Path) -> Dict[str, ModelStatus]:
    """获取目录内全部内置 SOTA 模型的状态字典。"""
    return {mid: get_model_status(mid, models_dir) for mid in MODEL_ORDER}


def get_required_model_ids(mode_id: str, skip_vocal_extract: bool = False) -> Tuple[str, ...]:
    """根据工作流模式和纯人声开关计算实际需要的模型 ID 列表。"""
    if mode_id == "lead_backing" and skip_vocal_extract:
        return ("karaoke_anvuew",)
    return WORKFLOW_MODES[mode_id].required_models


def get_missing_models_for_mode(
    mode_id: str,
    models_dir: str | Path,
    skip_vocal_extract: bool = False,
) -> List[ModelSpec]:
    """返回指定工作流在当前环境下尚未就绪的模型清单。"""
    required_ids = get_required_model_ids(mode_id, skip_vocal_extract=skip_vocal_extract)
    missing: List[ModelSpec] = []
    for mid in required_ids:
        status = get_model_status(mid, models_dir)
        if not status.is_ready:
            missing.append(MODEL_SPECS[mid])
    return missing


def auto_register_models(models_dir: str | Path) -> None:
    """将项目所需的 3 个 SOTA RoFormer 模型与 YAML 映射写入 audio_separator 的 models.json。"""
    try:
        from importlib.resources import files
    except ImportError:
        return

    try:
        models_json_path = Path(str(files("audio_separator").joinpath("models.json")))
    except Exception:
        return

    if not models_json_path.is_file():
        return

    try:
        data = json.loads(models_json_path.read_text(encoding="utf-8"))
    except Exception:
        return

    roformer_list = data.setdefault("roformer_download_list", {})
    changed = False

    # 清理早期版本中错误的 BS-Roformer-SW-Fixed 映射，避免名称冲突
    stale_key = "Roformer Model: BS-Roformer-SW-Fixed"
    if stale_key in roformer_list:
        roformer_list.pop(stale_key, None)
        changed = True

    root = Path(models_dir)
    for mid in MODEL_ORDER:
        spec = MODEL_SPECS[mid]
        yaml_exists = (root / spec.yaml_filename).is_file()
        if not yaml_exists:
            continue
        expected_mapping = {spec.filename: spec.yaml_filename}
        if roformer_list.get(spec.registration_name) != expected_mapping:
            roformer_list[spec.registration_name] = expected_mapping
            changed = True

    if changed:
        models_json_path.write_text(json.dumps(data, indent=4, ensure_ascii=False), encoding="utf-8")
