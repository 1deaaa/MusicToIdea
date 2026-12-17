"""将工作台的实际依赖整理成按用途下载的清单。"""

from pathlib import Path

from core.model_catalog import (
    DETTATO_STAGES,
    SONG_PROFILES,
    STEM_SCORE_PROFILES,
    MODEL_SPECS,
    OTHER_REFINE_MODEL_IDS,
    WORKFLOW_MODES,
    ModelSpec,
    ModelStatus,
    discover_soundfonts,
    find_group_for_model,
    get_best_available_muscriptor_model,
    get_missing_models_for_direct_midi,
    get_missing_models_for_mode,
    get_missing_models_for_other_refine,
    get_required_model_ids,
    recommend_game_model,
)


def missing_by_task(
    models_dir: Path,
    statuses: dict[str, ModelStatus],
    *,
    vram_gb: float | None,
    recommended_variant: str,
    variant: str = "auto",
) -> dict[str, list[ModelSpec]]:
    """复用工作台的缺件判断。声部细拆、跟拍和音源是可选扩展。"""
    plans = {
        key: get_missing_models_for_mode(key, models_dir)
        for key in ("vocal_inst", "six_stem_hybrid", "lead_backing", "full_flagship")
    }
    for profile in SONG_PROFILES:
        plans[profile] = get_missing_models_for_direct_midi(
            profile,
            models_dir,
            muscriptor_variant=variant,
            vram_gb=vram_gb,
            recommended_muscriptor=f"muscriptor_{recommended_variant}",
        )
    plans["six_stem_direct"] = get_missing_models_for_mode("six_stem_direct", models_dir)
    plans["other_refine"] = get_missing_models_for_other_refine(models_dir)
    plans["beat_this"] = [] if statuses["beat_this"].is_ready else [MODEL_SPECS["beat_this"]]
    plans["soundfont"] = [] if discover_soundfonts(models_dir) else [MODEL_SPECS["sgm_yamaha_grand_sf2"]]
    return plans


def license_warning(specs: list[ModelSpec]) -> tuple[str, str]:
    """按类型汇总使用提醒，区分许可不明与明示的非商用条款。"""
    labels, details = [], []
    for label, names in (
        ("仅限非商用", [s.short_name for s in specs if s.is_non_commercial]),
        ("许可待确认", [s.short_name for s in specs if s.license_unconfirmed]),
    ):
        if names:
            labels.append(label)
            details.append(label + " · " + "、".join(dict.fromkeys(names)))
    return " · ".join(labels), "\n".join(details)


def task_license_warnings(
    models_dir: Path, plans: dict[str, list[ModelSpec]], variant: str, recommended: str
) -> dict[str, tuple[str, str]]:
    """已安装的组件也要提示，按实际人声选择区分扒谱与分离。"""
    warnings = {}
    for key, missing in plans.items():
        ids = ()
        if key in WORKFLOW_MODES:
            ids = get_required_model_ids(key, models_dir=models_dir)
        elif key in STEM_SCORE_PROFILES:
            ids = get_required_model_ids("six_stem_hybrid", models_dir=models_dir, for_midi=True)
            ids += ("adtof_drums",)
            if key == "fusion":
                ids += DETTATO_STAGES
            selected = get_best_available_muscriptor_model(
                models_dir, preferred_variant=variant, recommended_variant=recommended
            )
            if selected:
                ids += (selected.spec.model_id,)
        elif key == "other_refine":
            ids = OTHER_REFINE_MODEL_IDS
        elif key == "dettato":
            ids = DETTATO_STAGES
        warnings[key] = license_warning([MODEL_SPECS[mid] for mid in ids] + missing)
    return warnings


def optional_upgrades(
    statuses: dict[str, ModelStatus],
    preferences: dict[str, str],
    *,
    vram_gb: float | None,
    recommended_variant: str,
    variant: str,
) -> dict[str, ModelSpec]:
    """仅在自动选型且本机只有较小版本时，推荐首次下载会选的档位。"""
    if not vram_gb or vram_gb <= 0:
        return {}
    targets = [recommend_game_model(vram_gb)]
    if variant == "auto":
        targets.append(f"muscriptor_{recommended_variant}")

    upgrades = {}
    for target in targets:
        group = find_group_for_model(target)
        if not group or preferences.get(group.group_id) in group.variant_ids:
            continue
        # 两个模型系列在目录中均按小、中、大排列。
        sizes = group.variant_ids
        index = sizes.index(target)
        if any(statuses[mid].is_ready for mid in sizes[index:]):
            continue
        if any(statuses[mid].is_ready for mid in sizes[:index]):
            upgrades[group.group_id] = MODEL_SPECS[target]
    return upgrades


def available_task(key: str, plans: dict[str, list[ModelSpec]]) -> str:
    """仅装了六轨组件时，工作台仍可直接使用快速分轨。"""
    if key == "six_stem_hybrid" and plans[key] and not plans["six_stem_direct"]:
        return "six_stem_direct"
    return key


def download_size(missing: list[ModelSpec], partial: dict[str, int] | None = None) -> str:
    """按断点估算下载量，损坏的整包需要重新校验。"""
    remaining = 0
    for spec in missing:
        cached = (partial or {}).get(spec.model_id, 0)
        if spec.model_format != "builtin_pt":
            remaining += spec.size_bytes - (cached if 0 < cached < spec.size_bytes else 0)
    if remaining >= 1024**3:
        return f"{remaining / 1024**3:.2f} GB"
    return f"{max(1, round(remaining / 1024**2))} MB" if remaining else "0 MB"
