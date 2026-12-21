"""`m2i models` 与 `m2i download-model` — 面向 AI Agent 的模型目录百科、硬件适配评估与智能探测下载 CLI。"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.m2i.registry import CommandContext, CommandResult, register_command
from core.model_catalog import (
    ALL_ASSET_ORDER,
    ALL_CARD_GROUPS,
    CATEGORY_MIDI,
    CATEGORY_SEPARATION,
    CATEGORY_SOUNDFONT,
    MIDI_MODEL_ORDER,
    MIDI_TARGET_PROFILES,
    MODEL_SPECS,
    NETDISK_URL,
    OTHER_REFINE_SUPPORTED_MODES,
    SEPARATION_MODEL_ORDER,
    SOUNDFONT_MODEL_ORDER,
    WORKFLOW_MODES,
    WORKFLOW_ORDER,
    evaluate_model_hardware_fit,
    find_group_for_model,
    get_all_model_statuses,
    get_missing_models_for_direct_midi,
    get_missing_models_for_mode,
    get_required_model_ids,
    vocal_separator_id,
    get_model_capability_profile,
    get_model_status,
    load_preferred_variants,
    resolve_effective_default_variant,
    resolve_model_target_spec,
    save_preferred_variant,
)

_CATEGORY_LABELS = {
    CATEGORY_SEPARATION: "音频分离模型",
    CATEGORY_MIDI: "转 MIDI 乐谱模型",
    CATEGORY_SOUNDFONT: "跨平台 MIDI 音源",
}


def _resolve_models_dir(ctx: CommandContext, raw_dir: Optional[str]) -> Path:
    if raw_dir:
        return Path(raw_dir).expanduser().resolve()
    return (ctx.repo_root / "models").resolve()


def _detect_hardware_safe(no_hw: bool) -> Optional[Any]:
    if no_hw:
        return None
    from core.pipeline import detect_hardware_info

    return detect_hardware_info()


def _hardware_to_dict(hw_info: Optional[Any]) -> Optional[Dict[str, Any]]:
    if hw_info is None:
        return None
    return {
        "cuda_available": bool(hw_info.cuda_available),
        "gpu_name": hw_info.gpu_name,
        "vram_gb": round(float(hw_info.vram_gb), 2) if hw_info.vram_gb is not None else None,
        "cpu_count": int(hw_info.cpu_count),
        "gpu_arch": hw_info.gpu_arch,
        "supports_bf16": bool(hw_info.supports_bf16),
        "supports_fp16": bool(hw_info.supports_fp16),
        "recommended_precision": hw_info.recommended_precision,
        "recommended_preset": hw_info.recommended_preset,
        "recommended_segment_size": int(hw_info.recommended_segment_size),
        "recommended_muscriptor_variant": hw_info.recommended_muscriptor_variant,
        "onnx_cuda_available": bool(hw_info.onnx_cuda_available),
        "summary_text": hw_info.summary_text,
    }


def _split_id_tokens(raw_ids: Sequence[str]) -> List[str]:
    tokens: List[str] = []
    for item in raw_ids:
        for part in str(item).split(","):
            tok = part.strip().lower()
            if tok and tok not in tokens:
                tokens.append(tok)
    return tokens


def _resolve_requested_model_ids(
    raw_ids: Sequence[str],
    *,
    expand_groups: bool,
    hw_info: Optional[Any],
    muscriptor_variant: str = "auto",
) -> List[str]:
    group_map = {grp.group_id.lower(): grp for grp in ALL_CARD_GROUPS}
    shorthand_groups = {
        "game": "game_group",
        "muscriptor": "muscriptor_group",
        "soundfont": "soundfont_group",
    }
    resolved: List[str] = []
    for tok in _split_id_tokens(raw_ids):
        if tok in MODEL_SPECS:
            if tok not in resolved:
                resolved.append(tok)
            continue
        grp_key = shorthand_groups.get(tok, tok)
        if grp_key in group_map:
            grp = group_map[grp_key]
            if expand_groups:
                for vid in grp.variant_ids:
                    if vid not in resolved:
                        resolved.append(vid)
            else:
                if grp.group_id == "muscriptor_group":
                    if muscriptor_variant in ("small", "medium", "large"):
                        picked = f"muscriptor_{muscriptor_variant}"
                    elif hw_info is not None:
                        picked = f"muscriptor_{hw_info.recommended_muscriptor_variant}"
                    else:
                        picked = grp.default_variant_id or "muscriptor_medium"
                elif grp.group_id == "soundfont_group":
                    picked = "sgm_yamaha_grand_sf2"
                else:
                    picked = grp.default_variant_id or grp.variant_ids[0]
                if picked not in resolved:
                    resolved.append(picked)
            continue
        valid_ids = ", ".join(ALL_ASSET_ORDER)
        raise ValueError(f"未知的模型标识 `{tok}`。可选模型 ID：{valid_ids}")
    return resolved


def _format_size(num_bytes: int) -> str:
    if num_bytes >= 1024 ** 3:
        return f"{num_bytes / (1024 ** 3):.2f} GB"
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    return f"{max(1, round(num_bytes / 1024))} KB"


def _build_model_entry(
    model_id: str,
    models_dir: Path,
    *,
    status: Any,
    part_bytes: int,
    default_variants_by_group: Dict[str, Optional[str]],
    hw_info: Optional[Any],
) -> Dict[str, Any]:
    spec = status.spec
    grp = find_group_for_model(model_id)
    grp_id = grp.group_id if grp is not None else model_id
    is_default = bool(grp is not None and len(grp.variant_ids) > 1 and default_variants_by_group.get(grp.group_id) == model_id)
    is_builtin = spec.model_format == "builtin_pt"

    if status.is_ready:
        state_code = "builtin_ready" if is_builtin else "ready"
    elif part_bytes > 0:
        state_code = "partial_cached"
    elif status.ckpt_exists and not status.ckpt_valid:
        state_code = "corrupt"
    else:
        state_code = "missing"

    profile = get_model_capability_profile(model_id)
    hw_fit = evaluate_model_hardware_fit(model_id, hw_info)

    return {
        "model_id": model_id,
        "group_id": grp_id,
        "short_name": spec.short_name,
        "display_name": spec.display_name,
        "category": spec.category,
        "category_label": _CATEGORY_LABELS.get(spec.category, spec.category),
        "model_format": spec.model_format,
        "status": state_code,
        "is_ready": bool(status.is_ready),
        "is_default": is_default,
        "is_builtin": is_builtin,
        "part_bytes": int(part_bytes),
        "reason": status.reason,
        "local_path": str(status.ckpt_path),
        "yaml_path": str(status.yaml_path) if spec.requires_yaml else "",
        "filename": spec.filename,
        "yaml_filename": spec.yaml_filename,
        "relative_subdir": spec.relative_subdir,
        "size_bytes": int(spec.size_bytes),
        "size_mb_text": spec.size_mb_text,
        "what_it_does": spec.role_summary,
        "track_role": spec.track_role,
        "metrics_badge": spec.metrics_badge,
        "effect_summary": profile.get("effect_summary", ""),
        "usage_hint": spec.usage_hint,
        "config_requirements": {
            "vram_half_gb": profile.get("vram_half_gb"),
            "vram_fp32_gb": profile.get("vram_fp32_gb"),
            "cpu_ram_gb": profile.get("cpu_ram_gb"),
            "min_vram_gb": profile.get("min_vram_gb"),
            "min_ram_gb": profile.get("min_ram_gb"),
            "supports_cpu": bool(profile.get("supports_cpu", True)),
            "recommended_precision": profile.get("recommended_precision", ""),
            "segment_tip": profile.get("segment_tip", ""),
            "audio_requirements": profile.get("audio_requirements", ""),
            "dependencies": profile.get("dependencies", ""),
            "config_tips": profile.get("config_tips", ""),
            "fits_current_hardware": hw_fit.get("fit"),
            "hardware_advice": hw_fit.get("advice", ""),
        },
        "license_id": spec.license_id,
        "license_unconfirmed": spec.license_unconfirmed,
        "is_non_commercial": bool(spec.is_non_commercial),
        "license_notice": spec.license_notice,
        "upstream_repo": spec.upstream_repo,
        "routes": {
            "cn_urls": list(spec.cn_urls),
            "global_urls": list(spec.global_urls),
        },
    }


def _configure_models(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "model_ids",
        nargs="*",
        help="可选：指定查看的一个或多个模型 ID（如 leap_xe muscriptor_medium）",
    )
    parser.add_argument(
        "--category",
        choices=("all", CATEGORY_SEPARATION, CATEGORY_MIDI, CATEGORY_SOUNDFONT),
        default="all",
        help="按类别筛选：all / separation / midi / soundfont",
    )
    parser.add_argument("--missing", action="store_true", help="仅显示尚未就绪/缺失的模型")
    parser.add_argument(
        "--for",
        dest="for_target",
        default=None,
        help="按目标场景查询所需与缺失模型（如 six_stem_hybrid、full_flagship、midi:auto、midi:vocals、recommended_midi、soundfont）",
    )
    parser.add_argument("--refine-other", action="store_true", help="配合 --for：包含细拆 Other 为弦乐/管乐的模型需求")
    parser.add_argument("--skip-vocal-extract", action="store_true", help="配合 --for lead_backing：跳过人声前置提取")
    parser.add_argument(
        "--muscriptor-variant",
        choices=("auto", "small", "medium", "large"),
        default="auto",
        help="配合 --for：指定或自动匹配 MuScriptor 档位",
    )
    parser.add_argument("--detail", action="store_true", help="在列表输出中展开每个模型的完整效果评测与配置需求")
    parser.add_argument("--rescan", action="store_true", help="先扫描并归位本地 models/ 中的手动导入文件后再统计")
    parser.add_argument("--no-hw", action="store_true", help="跳过本机 GPU/显存探测（纯静态查询，更快）")
    parser.add_argument("--models-dir", default=None, help="可选：自定义 models 目录路径")


@register_command(
    "models",
    aliases=("model-info", "model-list"),
    summary="查看全部模型用途、实测效果、配置/显存要求、工作流解锁条件与本地缺失清单",
    category="05_models",
    configure_parser=_configure_models,
)
def handle_models(ctx: CommandContext, args: argparse.Namespace) -> CommandResult:
    from core.downloader import get_part_file_path, rescan_and_mount_local_assets

    models_dir = _resolve_models_dir(ctx, args.models_dir)
    rescan_report: Optional[Dict[str, Any]] = None
    if args.rescan:
        mounted, errors = rescan_and_mount_local_assets(models_dir)
        rescan_report = {"mounted": mounted, "errors": errors}

    hw_info = _detect_hardware_safe(args.no_hw)
    rec_mus = (
        f"muscriptor_{hw_info.recommended_muscriptor_variant}"
        if hw_info is not None
        else "muscriptor_medium"
    )

    all_statuses = get_all_model_statuses(models_dir, include_midi=True, include_soundfonts=True)
    part_bytes_map: Dict[str, int] = {}
    for mid in ALL_ASSET_ORDER:
        p = get_part_file_path(mid, models_dir)
        part_bytes_map[mid] = p.stat().st_size if p.is_file() else 0

    default_variants_by_group = {
        grp.group_id: resolve_effective_default_variant(models_dir, grp, statuses=all_statuses)
        for grp in ALL_CARD_GROUPS
        if len(grp.variant_ids) > 1
    }

    target_res: Optional[Dict[str, Any]] = None
    if args.for_target:
        target_res = resolve_model_target_spec(
            args.for_target,
            models_dir,
            skip_vocal_extract=bool(args.skip_vocal_extract),
            refine_other_stems=bool(args.refine_other),
            muscriptor_variant=args.muscriptor_variant,
            recommended_muscriptor=rec_mus,
            vram_gb=hw_info.vram_gb if hw_info else None,
        )

    explicit_ids = (
        _resolve_requested_model_ids(
            args.model_ids,
            expand_groups=True,
            hw_info=hw_info,
            muscriptor_variant=args.muscriptor_variant,
        )
        if args.model_ids
        else []
    )

    candidate_ids = list(ALL_ASSET_ORDER)
    if explicit_ids:
        candidate_ids = explicit_ids
    elif target_res is not None:
        candidate_ids = list(target_res["required_model_ids"])
    if args.category != "all":
        candidate_ids = [mid for mid in candidate_ids if MODEL_SPECS[mid].category == args.category]
    if args.missing:
        candidate_ids = [mid for mid in candidate_ids if not all_statuses[mid].is_ready]

    entries = [
        _build_model_entry(
            mid,
            models_dir,
            status=all_statuses[mid],
            part_bytes=part_bytes_map.get(mid, 0),
            default_variants_by_group=default_variants_by_group,
            hw_info=hw_info,
        )
        for mid in candidate_ids
    ]

    # 工作流与转 MIDI 场景解锁总表
    workflows_summary = []
    for wid in WORKFLOW_ORDER:
        wf = WORKFLOW_MODES[wid]
        miss_base = [s.model_id for s in get_missing_models_for_mode(wid, models_dir, refine_other_stems=False)]
        miss_refine = (
            [s.model_id for s in get_missing_models_for_mode(wid, models_dir, refine_other_stems=True)]
            if wid in OTHER_REFINE_SUPPORTED_MODES
            else miss_base
        )
        workflows_summary.append(
            {
                "mode_id": wid,
                "title": wf.title,
                "badge": wf.badge,
                "description": wf.description,
                "required_models": list(get_required_model_ids(wid, models_dir=models_dir)),
                "missing_models": miss_base,
                "ready": len(miss_base) == 0,
                "supports_refine_other": wid in OTHER_REFINE_SUPPORTED_MODES,
                "missing_models_with_refine_other": miss_refine,
            }
        )

    midi_targets_summary = []
    for tid, prof in MIDI_TARGET_PROFILES.items():
        miss_t = [
            s.model_id
            for s in get_missing_models_for_direct_midi(
                tid,
                models_dir,
                skip_separation=False,
                refine_other_stems=bool(args.refine_other),
                muscriptor_variant=args.muscriptor_variant,
                recommended_muscriptor=rec_mus,
                vram_gb=hw_info.vram_gb if hw_info else None,
            )
        ]
        midi_targets_summary.append(
            {
                "target_id": tid,
                "title": prof.title,
                "subtitle": prof.subtitle,
                "engine_label": prof.engine_label,
                "recommended_models": [
                    vocal_separator_id(models_dir, for_midi=True) if mid == "leap_xe" else mid
                    for mid in prof.recommended_models
                ],
                "missing_models": miss_t,
                "ready": len(miss_t) == 0,
            }
        )

    card_groups_summary = [
        {
            "group_id": grp.group_id,
            "title": grp.title,
            "category": grp.category,
            "variant_ids": list(grp.variant_ids),
            "installed_variants": [vid for vid in grp.variant_ids if all_statuses[vid].is_ready],
            "effective_default_variant": default_variants_by_group.get(grp.group_id),
        }
        for grp in ALL_CARD_GROUPS
        if len(grp.variant_ids) > 1
    ]

    sep_ready = sum(1 for m in SEPARATION_MODEL_ORDER if all_statuses[m].is_ready)
    midi_ready = sum(1 for m in MIDI_MODEL_ORDER if all_statuses[m].is_ready)
    sf_ready = sum(1 for m in SOUNDFONT_MODEL_ORDER if all_statuses[m].is_ready)

    data = {
        "models_dir": str(models_dir),
        "netdisk_url": NETDISK_URL,
        "hardware": _hardware_to_dict(hw_info),
        "rescan": rescan_report,
        "target_resolution": target_res,
        "summary": {
            "total": len(ALL_ASSET_ORDER),
            "ready": sep_ready + midi_ready + sf_ready,
            "missing": len(ALL_ASSET_ORDER) - (sep_ready + midi_ready + sf_ready),
            "by_category": {
                CATEGORY_SEPARATION: {"ready": sep_ready, "total": len(SEPARATION_MODEL_ORDER)},
                CATEGORY_MIDI: {"ready": midi_ready, "total": len(MIDI_MODEL_ORDER)},
                CATEGORY_SOUNDFONT: {"ready": sf_ready, "total": len(SOUNDFONT_MODEL_ORDER)},
            },
        },
        "models": entries,
        "workflows": workflows_summary,
        "midi_targets": midi_targets_summary,
        "card_groups": card_groups_summary,
    }

    lines = [
        f"## Music2Idea 模型与音源百科 (`{models_dir}`)",
        f"- **总体就绪**：分离 `{sep_ready}/{len(SEPARATION_MODEL_ORDER)}` · 转 MIDI `{midi_ready}/{len(MIDI_MODEL_ORDER)}` · 专业音源 `{sf_ready}/{len(SOUNDFONT_MODEL_ORDER)}`",
    ]
    if hw_info is not None:
        lines.append(
            f"- **本机硬件**：{hw_info.summary_text} · 推荐 MuScriptor 档位 `{hw_info.recommended_muscriptor_variant}`"
        )
    if rescan_report is not None:
        lines.append(
            f"- **本地扫描归位**：已挂载 {len(rescan_report['mounted'])} 项"
            + (f"（异常 {len(rescan_report['errors'])} 项）" if rescan_report["errors"] else "")
        )
    if target_res is not None:
        miss_txt = ", ".join(target_res["missing_model_ids"]) if target_res["missing_model_ids"] else "无（已全部就绪）"
        lines.append(
            f"- **目标场景 `{target_res['label']}`**：需 `{', '.join(target_res['required_model_ids'])}` · 缺失 `{miss_txt}`"
        )

    show_detailed = bool(args.detail or explicit_ids)
    if not entries:
        lines.append("\n- 符合当前筛选条件的模型为 0 项（可能已全部就绪）。")
    else:
        cur_cat = None
        for e in entries:
            if e["category"] != cur_cat:
                cur_cat = e["category"]
                lines.append(f"\n### {_CATEGORY_LABELS.get(cur_cat, cur_cat)}")
            if e["is_ready"]:
                st_badge = "✓ 内置就绪" if e["is_builtin"] else ("✓ 已就绪(默认)" if e["is_default"] else "✓ 已就绪")
            elif e["part_bytes"] > 0:
                st_badge = f"⏸ 已缓存 {_format_size(e['part_bytes'])}"
            else:
                st_badge = "✕ 缺失"
            nc_tag = " · 权重许可待确认" if e["license_unconfirmed"] else f" · {e['license_id']}"
            if e["is_non_commercial"]:
                nc_tag += "（仅限非商用）"
            lines.append(
                f"- **`{e['model_id']}`** — {e['display_name']} [{st_badge} · {e['size_mb_text']}{nc_tag}]"
            )
            lines.append(f"  - **用途**：{e['what_it_does']}")
            if show_detailed:
                lines.append(f"  - **效果与定位**：{e['effect_summary'] or e['metrics_badge']}")
                cfg = e["config_requirements"]
                lines.append(
                    f"  - **配置需求**：{cfg['recommended_precision']} | 分段 `{cfg['segment_tip']}` | 本机适配：{cfg['hardware_advice']}"
                )
                if e["usage_hint"]:
                    lines.append(f"  - **使用建议**：{e['usage_hint']}")

    if not explicit_ids and not args.missing and not args.for_target:
        lines.append("\n### 工作流与转 MIDI 场景缺失速查")
        for wf in workflows_summary:
            st = "✓ 已解锁" if wf["ready"] else f"缺 {', '.join(wf['missing_models'])}"
            lines.append(f"- **分离 `{wf['mode_id']}`**（{wf['title']}）：{st}")
        for mt in midi_targets_summary:
            st = "✓ 已解锁" if mt["ready"] else f"缺 {', '.join(mt['missing_models'])}"
            lines.append(f"- **扒谱 `midi:{mt['target_id']}`**（{mt['title']}）：{st}")
        lines.append("\n> 提示：运行 `m2i download-model <model_id...>` 或 `m2i download-model --for <场景>` 可走智能双线测速探测链路自动断点下载。")

    return CommandResult(ok=True, data=data, text="\n".join(lines))


def _configure_download(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "model_ids",
        nargs="*",
        help="要下载的一个或多个模型 ID（如 leap_xe sw_fixed 或 muscriptor_small）",
    )
    parser.add_argument(
        "--for",
        dest="for_target",
        default=None,
        help="自动补齐指定场景所需的全部缺失模型（如 six_stem_hybrid、full_flagship、midi:auto、recommended_midi、soundfont）",
    )
    parser.add_argument("--refine-other", action="store_true", help="配合 --for：一并下载细拆 Other 所需的弦乐/管乐模型")
    parser.add_argument("--skip-vocal-extract", action="store_true", help="配合 --for lead_backing：跳过 leap_xe")
    parser.add_argument(
        "--muscriptor-variant",
        choices=("auto", "small", "medium", "large"),
        default="auto",
        help="配合 --for 或 muscriptor_group 时指定档位（默认 auto 按本机显存自动挑选）",
    )
    parser.add_argument(
        "--route",
        choices=("auto", "cn_mirror", "global"),
        default="auto",
        help="下载线路策略：auto（并发测速自动选优并回退）/ cn_mirror / global",
    )
    parser.add_argument(
        "--probe-only",
        "--dry-run",
        action="store_true",
        dest="probe_only",
        help="仅走测速探测链路并输出候选线路延迟与下载计划，不写入权重文件",
    )
    parser.add_argument(
        "--set-default",
        action="store_true",
        help="下载多规格模型后自动将其设为工作默认（如 game_large / muscriptor_medium / sgm_yamaha_grand_sf2）",
    )
    parser.add_argument(
        "--rescan-first",
        action="store_true",
        help="下载前先扫描归位本地 models/ 下手动放置的文件，避免重复下载",
    )
    parser.add_argument("--no-hw", action="store_true", help="跳过本机硬件探测")
    parser.add_argument("--models-dir", default=None, help="可选：自定义 models 目录路径")


@register_command(
    "download-model",
    aliases=("download", "model-download"),
    summary="通过智能双线测速探测与断点续传链路下载并校验指定模型或整套场景缺失模型",
    category="05_models",
    configure_parser=_configure_download,
)
def handle_download_model(ctx: CommandContext, args: argparse.Namespace) -> CommandResult:
    from core.downloader import (
        ROUTE_LABELS,
        download_model,
        get_part_file_path,
        probe_model_routes,
        rescan_and_mount_local_assets,
    )

    models_dir = _resolve_models_dir(ctx, args.models_dir)
    if not args.model_ids and not args.for_target:
        return CommandResult(
            ok=False,
            error="请指定要下载的模型 ID，或通过 `--for <场景>` 指定目标（先用 `m2i models` 查看可用清单）。",
            exit_code=1,
        )

    rescan_report: Optional[Dict[str, Any]] = None
    if args.rescan_first and not args.probe_only:
        mounted, errors = rescan_and_mount_local_assets(models_dir)
        rescan_report = {"mounted": mounted, "errors": errors}

    hw_info = _detect_hardware_safe(args.no_hw)
    rec_mus = (
        f"muscriptor_{hw_info.recommended_muscriptor_variant}"
        if hw_info is not None
        else "muscriptor_medium"
    )

    requested_ids: List[str] = []
    target_res: Optional[Dict[str, Any]] = None
    if args.for_target:
        target_res = resolve_model_target_spec(
            args.for_target,
            models_dir,
            skip_vocal_extract=bool(args.skip_vocal_extract),
            refine_other_stems=bool(args.refine_other),
            muscriptor_variant=args.muscriptor_variant,
            recommended_muscriptor=rec_mus,
            vram_gb=hw_info.vram_gb if hw_info else None,
        )
        for mid in target_res["required_model_ids"]:
            if mid not in requested_ids:
                requested_ids.append(mid)

    if args.model_ids:
        for mid in _resolve_requested_model_ids(
            args.model_ids,
            expand_groups=False,
            hw_info=hw_info,
            muscriptor_variant=args.muscriptor_variant,
        ):
            if mid not in requested_ids:
                requested_ids.append(mid)

    already_ready: List[Dict[str, Any]] = []
    pending_ids: List[str] = []
    builtin_missing: List[str] = []
    for mid in requested_ids:
        st = get_model_status(mid, models_dir)
        spec = MODEL_SPECS[mid]
        if st.is_ready:
            already_ready.append({"model_id": mid, "short_name": spec.short_name, "path": str(st.ckpt_path)})
        elif spec.model_format == "builtin_pt":
            builtin_missing.append(mid)
        else:
            pending_ids.append(mid)

    if builtin_missing:
        names = ", ".join(builtin_missing)
        return CommandResult(
            ok=False,
            error=f"模型 {names} 属于内置安装包权重（transkun==2.0.1），未在当前环境检测到，请检查 requirements 安装。",
            exit_code=1,
        )

    probe_results: List[Dict[str, Any]] = []
    total_bytes = 0
    cached_bytes = 0
    for mid in pending_ids:
        spec = MODEL_SPECS[mid]
        probe = probe_model_routes(spec, route_mode=args.route)
        part_path = get_part_file_path(mid, models_dir)
        part_sz = part_path.stat().st_size if part_path.is_file() else 0
        total_bytes += spec.size_bytes
        cached_bytes += min(part_sz, spec.size_bytes)
        hw_fit = evaluate_model_hardware_fit(mid, hw_info)
        probe_results.append(
            {
                "model_id": mid,
                "short_name": spec.short_name,
                "filename": spec.filename,
                "size_bytes": spec.size_bytes,
                "size_mb_text": spec.size_mb_text,
                "cached_part_bytes": part_sz,
                "yaml_ready": (not spec.requires_yaml) or (models_dir / spec.yaml_filename).is_file(),
                "cn_rtt_ms": probe["cn_rtt_ms"],
                "global_rtt_ms": probe["global_rtt_ms"],
                "cn_speed_mbps": probe.get("cn_speed_mbps"),
                "global_speed_mbps": probe.get("global_speed_mbps"),
                "selected_primary_route": probe["selected_primary"],
                "candidate_urls": [{"route": lbl, "url": url} for lbl, url in probe["candidates"]],
                "hardware_fit": hw_fit,
            }
        )

    if args.probe_only:
        data = {
            "probe_only": True,
            "models_dir": str(models_dir),
            "route_mode": args.route,
            "route_label": ROUTE_LABELS.get(args.route, args.route),
            "target_resolution": target_res,
            "already_ready": already_ready,
            "pending": probe_results,
            "total_download_bytes": total_bytes,
            "cached_part_bytes": cached_bytes,
            "netdisk_url": NETDISK_URL,
        }
        lines = [
            f"## 模型下载探测预览（未实际下载）— 路线：`{ROUTE_LABELS.get(args.route, args.route)}`",
            f"- **目标目录**：`{models_dir}`",
            f"- **已就绪跳过**：{len(already_ready)} 项"
            + (f"（{', '.join(x['model_id'] for x in already_ready)}）" if already_ready else ""),
            f"- **待下载模型**：{len(probe_results)} 项 · 预计总体积 `{_format_size(total_bytes)}`"
            + (f"（已有断点缓存 `{_format_size(cached_bytes)}`）" if cached_bytes else ""),
        ]
        for pr in probe_results:
            rtt_info = []
            if pr["cn_rtt_ms"] is not None:
                rtt_info.append(f"国内镜像 {pr['cn_rtt_ms']:.0f}ms")
            if pr["global_rtt_ms"] is not None:
                rtt_info.append(f"官方源 {pr['global_rtt_ms']:.0f}ms")
            rtt_str = " / ".join(rtt_info) if rtt_info else "指定单线"
            lines.append(
                f"  - **`{pr['model_id']}`** ({pr['size_mb_text']}) · 首选 `{pr['selected_primary_route'] or '无'}` ({rtt_str})"
                + ("" if pr["yaml_ready"] else f" · ⚠️ 缺配套 YAML `{MODEL_SPECS[pr['model_id']].yaml_filename}`")
            )
            lines.append(f"    - 硬件适配：{pr['hardware_fit'].get('advice', '')}")
        return CommandResult(ok=True, data=data, text="\n".join(lines))

    # 执行实际断点下载（复用 core.downloader.download_model 智能探测 + Range 续传 + 完整性校验 + 自动注册）
    downloaded: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []
    default_updated: List[Dict[str, str]] = []
    logs: List[str] = []

    def _emit_stderr(msg: str) -> None:
        if not ctx.as_json:
            print(msg, file=sys.stderr, flush=True)

    for idx, mid in enumerate(pending_ids, start=1):
        spec = MODEL_SPECS[mid]
        _emit_stderr(f"[{idx}/{len(pending_ids)}] 准备下载 {spec.short_name} ({spec.size_mb_text})...")
        last_print = [0.0]

        def _on_progress(prog: Any, _mid: str = mid, _last: List[float] = last_print) -> None:
            now = time.monotonic()
            if prog.stage_text == "下载完成并校验通过" or (now - _last[0] >= 3.0):
                _last[0] = now
                total = max(1, prog.total_bytes)
                pct = min(100.0, prog.downloaded_bytes * 100.0 / total)
                speed_mb = prog.speed_bps / (1024 * 1024)
                _emit_stderr(
                    f"  [{_mid}] {prog.route_label} | {pct:5.1f}% ({_format_size(prog.downloaded_bytes)}/{_format_size(total)})"
                    + (f" · {speed_mb:.2f} MB/s" if speed_mb > 0.01 else "")
                )

        def _on_log(msg: str) -> None:
            logs.append(msg)
            _emit_stderr(f"  {msg}")

        try:
            pr = probe_results[idx - 1]
            pre_candidates = [(item["route"], item["url"]) for item in pr["candidate_urls"]]
            out_path = download_model(
                model_id=mid,
                models_dir=models_dir,
                route_mode=args.route,
                progress_cb=_on_progress,
                log_cb=_on_log,
                candidate_urls=pre_candidates,
            )
            downloaded.append(
                {
                    "model_id": mid,
                    "short_name": spec.short_name,
                    "path": str(out_path),
                    "size_bytes": spec.size_bytes,
                }
            )
        except Exception as exc:
            failed.append({"model_id": mid, "short_name": spec.short_name, "error": str(exc)})

    if args.set_default:
        ready_or_dl = [x["model_id"] for x in already_ready] + [x["model_id"] for x in downloaded]
        for mid in ready_or_dl:
            grp = find_group_for_model(mid)
            if grp is not None and len(grp.variant_ids) > 1 and get_model_status(mid, models_dir).is_ready:
                save_preferred_variant(models_dir, grp.group_id, mid)
                default_updated.append({"group_id": grp.group_id, "model_id": mid})

    post_target_res: Optional[Dict[str, Any]] = None
    if args.for_target:
        post_target_res = resolve_model_target_spec(
            args.for_target,
            models_dir,
            skip_vocal_extract=bool(args.skip_vocal_extract),
            refine_other_stems=bool(args.refine_other),
            muscriptor_variant=args.muscriptor_variant,
            recommended_muscriptor=rec_mus,
            vram_gb=hw_info.vram_gb if hw_info else None,
        )

    all_ok = len(failed) == 0
    data = {
        "probe_only": False,
        "models_dir": str(models_dir),
        "route_mode": args.route,
        "rescan": rescan_report,
        "already_ready": already_ready,
        "downloaded": downloaded,
        "failed": failed,
        "default_updated": default_updated,
        "probe_details": probe_results,
        "target_resolution": post_target_res,
        "logs": logs,
        "netdisk_url": NETDISK_URL,
    }

    lines = [
        f"## 模型下载报告 — `{models_dir}`",
        f"- **线路策略**：{ROUTE_LABELS.get(args.route, args.route)}",
        f"- **已就绪跳过**：{len(already_ready)} 项 · **本次下载成功**：{len(downloaded)} 项 · **失败**：{len(failed)} 项",
    ]
    for item in downloaded:
        lines.append(f"- ✓ `{item['model_id']}` ({item['short_name']}) → `{item['path']}`")
    for item in already_ready:
        lines.append(f"- · `{item['model_id']}` ({item['short_name']}) 已在本地就绪")
    for item in default_updated:
        lines.append(f"- ★ 已将 `{item['model_id']}` 设为 `{item['group_id']}` 工作默认")
    if failed:
        lines.append("\n### 下载失败项")
        for item in failed:
            lines.append(f"- ✕ `{item['model_id']}` ({item['short_name']})：{item['error']}")
        lines.append(f"\n> 提示：可尝试切换 `--route cn_mirror` 或 `--route global`，或从网盘 ({NETDISK_URL}) 手工下载后放入 `{models_dir}` 并运行 `m2i models --rescan` 自动归位。")

    if post_target_res is not None:
        st_txt = "已全部就绪 ✓" if post_target_res["ready"] else f"仍缺 {', '.join(post_target_res['missing_model_ids'])}"
        lines.append(f"- **目标场景 `{post_target_res['label']}` 状态**：{st_txt}")

    err_summary = "; ".join(f"{x['model_id']}: {x['error']}" for x in failed)
    return CommandResult(
        ok=all_ok,
        data=data,
        text="\n".join(lines),
        error=err_summary,
        exit_code=0 if all_ok else 1,
    )
