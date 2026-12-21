"""多线路断点续传模型下载器与本地网盘权重导入工具（支持 .ckpt / .onnx / .safetensors / .zip）。"""

from __future__ import annotations

import hashlib
import os
import shutil
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

from core.model_catalog import (
    ALL_ASSET_ORDER,
    ALL_MODEL_ORDER,
    CATEGORY_SEPARATION,
    MODEL_SPECS,
    ModelSpec,
    auto_register_models,
    find_group_for_model,
    get_model_status,
    get_model_target_dir,
    inspect_muscriptor_safetensors_variant,
    load_preferred_variants,
    save_preferred_variant,
    validate_ckpt_file,
    validate_onnx_file,
    validate_safetensors_file,
    validate_soundfont_file,
    validate_zip_onnx_dir,
)


_USER_AGENT = "Music2Idea/2.1"

ROUTE_AUTO = "auto"
ROUTE_CN_MIRROR = "cn_mirror"
ROUTE_GLOBAL = "global"

ROUTE_LABELS = {
    ROUTE_AUTO: "智能双线（自动测速与回退）",
    ROUTE_CN_MIRROR: "国内镜像优先（hf-mirror / GitHub 加速）",
    ROUTE_GLOBAL: "海外官方源（huggingface.co / GitHub）",
}

# 手动导入时可自动识别的文件名别名（全部小写比较）
IMPORT_FILENAME_ALIASES = {
    "bs_roformer_karaoke_anvuew.ckpt": "karaoke_anvuew",
    "bs_bowed_str2_gilliaaan.ckpt": "bowed_strings",
    "gilliaan_bsroformer_bowedstrings_v2.ckpt": "bowed_strings",
    "bs_mega_53stem_wind_mvsep.ckpt": "wind_mega53",
    "final0.ckpt": "beat_this",
    "beat_this-final0.ckpt": "beat_this",
    "adtof_frame_rnn.onnx": "adtof_drums",
    "game-1.0.3-small-onnx.zip": "game_small",
    "game-1.0.3-medium-onnx.zip": "game_medium",
    "game-1.0.3-large-onnx.zip": "game_large",
    "muscriptor-small.safetensors": "muscriptor_small",
    "muscriptor_small.safetensors": "muscriptor_small",
    "muscriptor-medium.safetensors": "muscriptor_medium",
    "muscriptor_medium.safetensors": "muscriptor_medium",
    "muscriptor-large.safetensors": "muscriptor_large",
    "muscriptor_large.safetensors": "muscriptor_large",
    "2.0.pt": "transkun_v2",
    "transkun_2.0.pt": "transkun_v2",
    "musescore_general.sf3": "musescore_general_sf3",
    "musescore_general.sf2": "musescore_general_sf3",
    "sgm-v2.01-yamahagrand-guit-bass-v2.7.sf2": "sgm_yamaha_grand_sf2",
    "orpheus_18.06.2020.sf2": "orpheus_hd_sf2",
}


class DownloadCancelledError(RuntimeError):
    """用户主动取消下载时抛出的异常，保留 .part 断点文件以便续传。"""


@dataclass(frozen=True)
class DownloadProgress:
    """下载进度快照，供 UI 线程刷新进度条、速率与剩余时间。"""

    model_id: str
    filename: str
    downloaded_bytes: int
    total_bytes: int
    speed_bps: float
    eta_seconds: Optional[float]
    route_label: str
    stage_text: str


ProgressCallback = Callable[[DownloadProgress], None]
LogCallback = Callable[[str], None]


def get_part_file_path(model_id: str, models_dir: str | Path) -> Path:
    """返回指定模型断点缓存文件 .part 的规范路径。"""
    spec = MODEL_SPECS[model_id]
    root = Path(models_dir)
    if spec.model_format == "zip_onnx":
        return root / "midi" / f"{spec.filename}.part"
    return get_model_target_dir(spec, root) / f"{spec.filename}.part"


def _probe_route_metrics(url: str, timeout: float = 4.5, sample_bytes: int = 524_288) -> Dict[str, Any]:
    """探测单个地址的连通性、首包耗时（TTFB）与小样本真实下行吞吐速率（剔除建连/跳转握手干扰）。"""
    metrics: Dict[str, Any] = {
        "reachable": False,
        "ttfb_s": None,
        "speed_bps": 0.0,
        "sample_bytes": 0,
    }
    if not url:
        return metrics

    headers = {"User-Agent": _USER_AGENT}
    if sample_bytes > 0:
        headers["Range"] = f"bytes=0-{sample_bytes - 1}"

    start = time.monotonic()
    try:
        with requests.get(
            url,
            headers=headers,
            stream=True,
            allow_redirects=True,
            timeout=(timeout, timeout),
        ) as resp:
            if resp.status_code not in (200, 206):
                return metrics

            metrics["reachable"] = True
            metrics["ttfb_s"] = time.monotonic() - start

            if sample_bytes > 0:
                downloaded = 0
                transfer_start = time.monotonic()
                for chunk in resp.iter_content(chunk_size=32_768):
                    if not chunk:
                        continue
                    downloaded += len(chunk)
                    elapsed = max(time.monotonic() - transfer_start, 0.005)
                    metrics["sample_bytes"] = downloaded
                    metrics["speed_bps"] = downloaded / elapsed
                    if downloaded >= sample_bytes or elapsed >= timeout:
                        break
    except requests.RequestException:
        pass
    return metrics


def _head_latency(url: str, timeout: float = 4.0) -> Optional[float]:
    """探测单个地址的连通性与首包响应耗时（秒），不可用时返回 None。"""
    headers = {"User-Agent": _USER_AGENT}
    start = time.monotonic()
    try:
        resp = requests.head(url, headers=headers, allow_redirects=True, timeout=timeout)
        if 200 <= resp.status_code < 400:
            return time.monotonic() - start
        # 部分 CDN 对 HEAD 返回 405，退回小字节 Range GET 探测
        if resp.status_code == 405:
            range_headers = {**headers, "Range": "bytes=0-0"}
            r2 = requests.get(url, headers=range_headers, stream=True, allow_redirects=True, timeout=timeout)
            r2.close()
            if r2.status_code in (200, 206):
                return time.monotonic() - start
    except requests.RequestException:
        return None
    return None


def _select_faster_route(cn_metrics: Dict[str, Any], global_metrics: Dict[str, Any]) -> bool:
    """比较国内镜像与官方源探测结果，返回是否应优先使用官方源（无任何偏向国内的硬编码阈值）。"""
    cn_ok = bool(cn_metrics.get("reachable"))
    gl_ok = bool(global_metrics.get("reachable"))
    if gl_ok and not cn_ok:
        return True
    if cn_ok and not gl_ok:
        return False
    if not cn_ok and not gl_ok:
        return False

    min_sample = 32 * 1024
    cn_bps = float(cn_metrics.get("speed_bps") or 0.0) if int(cn_metrics.get("sample_bytes") or 0) >= min_sample else 0.0
    gl_bps = float(global_metrics.get("speed_bps") or 0.0) if int(global_metrics.get("sample_bytes") or 0) >= min_sample else 0.0
    if cn_bps > 0.0 and gl_bps > 0.0:
        return gl_bps > cn_bps

    cn_rtt = cn_metrics.get("ttfb_s")
    gl_rtt = global_metrics.get("ttfb_s")
    if gl_rtt is not None and cn_rtt is not None:
        return float(gl_rtt) < float(cn_rtt)
    return gl_rtt is not None and cn_rtt is None


def probe_model_routes(spec: ModelSpec, route_mode: str = ROUTE_AUTO) -> Dict[str, Any]:
    """探测并生成指定模型的候选下载线路及双端延迟与吞吐速率信息。"""
    cn_label = "国内镜像"
    global_label = "官方源"
    cn_entries = [(cn_label, url) for url in spec.cn_urls]
    global_entries = [(global_label, url) for url in spec.global_urls]

    if route_mode == ROUTE_CN_MIRROR:
        return {
            "route_mode": route_mode,
            "cn_rtt_ms": None,
            "global_rtt_ms": None,
            "cn_speed_mbps": None,
            "global_speed_mbps": None,
            "selected_primary": cn_label if cn_entries else None,
            "candidates": cn_entries,
        }
    if route_mode == ROUTE_GLOBAL:
        return {
            "route_mode": route_mode,
            "cn_rtt_ms": None,
            "global_rtt_ms": None,
            "cn_speed_mbps": None,
            "global_speed_mbps": None,
            "selected_primary": global_label if global_entries else None,
            "candidates": global_entries,
        }

    # 智能双线模式：并发测速（优先比较剔除握手延迟后的真实下行吞吐速率，无样本时比较 TTFB；去除 150ms 国内偏向）
    cn_probe = spec.cn_urls[0] if spec.cn_urls else ""
    global_probe = spec.global_urls[0] if spec.global_urls else ""

    cn_metrics: Dict[str, Any] = {"reachable": False, "ttfb_s": None, "speed_bps": 0.0, "sample_bytes": 0}
    global_metrics: Dict[str, Any] = {"reachable": False, "ttfb_s": None, "speed_bps": 0.0, "sample_bytes": 0}
    if cn_probe or global_probe:
        with ThreadPoolExecutor(max_workers=2) as pool:
            cn_future = pool.submit(_probe_route_metrics, cn_probe) if cn_probe else None
            global_future = pool.submit(_probe_route_metrics, global_probe) if global_probe else None
            cn_metrics = cn_future.result() if cn_future else cn_metrics
            global_metrics = global_future.result() if global_future else global_metrics

    prefer_global = _select_faster_route(cn_metrics, global_metrics)
    candidates = (global_entries + cn_entries) if prefer_global else (cn_entries + global_entries)

    cn_rtt = cn_metrics.get("ttfb_s")
    gl_rtt = global_metrics.get("ttfb_s")
    cn_bps = float(cn_metrics.get("speed_bps") or 0.0) if int(cn_metrics.get("sample_bytes") or 0) >= 32 * 1024 else 0.0
    gl_bps = float(global_metrics.get("speed_bps") or 0.0) if int(global_metrics.get("sample_bytes") or 0) >= 32 * 1024 else 0.0

    return {
        "route_mode": route_mode,
        "cn_rtt_ms": round(float(cn_rtt) * 1000.0, 1) if cn_rtt is not None else None,
        "global_rtt_ms": round(float(gl_rtt) * 1000.0, 1) if gl_rtt is not None else None,
        "cn_speed_mbps": round(cn_bps / (1024.0 * 1024.0), 2) if cn_bps > 0 else None,
        "global_speed_mbps": round(gl_bps / (1024.0 * 1024.0), 2) if gl_bps > 0 else None,
        "selected_primary": candidates[0][0] if candidates else None,
        "candidates": candidates,
    }


def build_candidate_urls(spec: ModelSpec, route_mode: str = ROUTE_AUTO) -> List[Tuple[str, str]]:
    """根据用户选择的网络路线生成有序候选下载列表 [(线路标签, URL), ...]。"""
    return list(probe_model_routes(spec, route_mode=route_mode)["candidates"])


def _parse_total_bytes(resp: requests.Response, resume_offset: int, expected_size: int) -> int:
    """结合 HTTP 响应头解析目标文件总字节数。"""
    content_range = resp.headers.get("Content-Range", "")
    if "/" in content_range:
        tail = content_range.rsplit("/", 1)[-1].strip()
        if tail.isdigit():
            return int(tail)

    content_length = resp.headers.get("Content-Length", "")
    if content_length.isdigit():
        length_val = int(content_length)
        if resp.status_code == 206:
            return resume_offset + length_val
        return length_val

    return expected_size


def _validate_single_file(spec: ModelSpec, file_path: Path, *, verify_onnx: bool = True) -> Tuple[bool, str]:
    """根据模型格式执行对应的完整性与容器结构校验。"""
    fmt = spec.model_format
    if fmt == "safetensors":
        if spec.sha256:
            with file_path.open("rb") as fh:
                if hashlib.file_digest(fh, "sha256").hexdigest() != spec.sha256:
                    return False, "权重校验值与指定模型不符，请检查文件或重新下载。"
        return validate_safetensors_file(file_path, min_size_bytes=spec.min_size_bytes)
    if fmt == "soundfont":
        return validate_soundfont_file(file_path, min_size_bytes=spec.min_size_bytes)
    if fmt == "onnx":
        return validate_onnx_file(file_path, min_size_bytes=spec.min_size_bytes, verify_session=verify_onnx)
    if fmt == "zip_onnx":
        try:
            size = file_path.stat().st_size
            if size < spec.min_size_bytes:
                return False, f"压缩包体积过小 ({size:,} 字节)"
            with zipfile.ZipFile(file_path, "r") as zf:
                names = [n.replace("\\", "/") for n in zf.namelist() if not n.endswith("/")]
                for req in spec.required_archive_files:
                    if not any(n == req or n.endswith(f"/{req}") for n in names):
                        return False, f"压缩包内缺少必要文件: {req}"
            return True, "校验通过"
        except Exception as exc:
            return False, f"ZIP 压缩包结构损坏: {exc}"
    return validate_ckpt_file(file_path, min_size_bytes=spec.min_size_bytes, require_zip=True)


def _extract_zip_onnx_archive(
    zip_path: Path,
    target_dir: Path,
    spec: ModelSpec,
    *,
    verify_sessions: bool = True,
) -> Path:
    """将 GAME v1.0.3 ONNX 压缩包安全原子解压至目标目录（自动展平单层顶目录）。"""
    staging = target_dir.with_name(f"{target_dir.name}.extract_tmp")
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = [m for m in zf.infolist() if not m.is_dir()]
            # 检测是否存在统一前缀目录（如 GAME-1.0.3-small-onnx/）
            top_dirs = {
                Path(m.filename.replace("\\", "/")).parts[0]
                for m in members
                if len(Path(m.filename.replace("\\", "/")).parts) > 1
            }
            has_single_root = len(top_dirs) == 1 and all(
                len(Path(m.filename.replace("\\", "/")).parts) > 1 for m in members
            )

            for member in members:
                rel_parts = Path(member.filename.replace("\\", "/")).parts
                if has_single_root:
                    rel_parts = rel_parts[1:]
                if not rel_parts or any(part in ("..", "") for part in rel_parts):
                    continue
                dest = staging.joinpath(*rel_parts)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src_f, open(dest, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)

        ok, _, reason = validate_zip_onnx_dir(
            staging,
            spec.required_archive_files,
            min_total_bytes=spec.min_size_bytes,
            verify_sessions=verify_sessions,
        )
        if not ok:
            raise RuntimeError(f"解压内容校验失败: {reason}")

        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging, target_dir)
        return target_dir
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def _ensure_companion_files(
    spec: ModelSpec,
    target_dir: Path,
    route_mode: str,
    log_cb: Optional[LogCallback],
    *,
    prefer_global: bool = False,
) -> None:
    """下载或补齐模型同级辅助文件（如 MuScriptor 的 config.json），沿用主权重胜出线路顺序。"""
    if not spec.companion_files:
        return
    target_dir.mkdir(parents=True, exist_ok=True)
    for rel_name, cn_urls, global_urls, fallback_text in spec.companion_files:
        dest = target_dir / rel_name
        if dest.is_file() and dest.stat().st_size > 0:
            continue
        if route_mode == ROUTE_CN_MIRROR:
            urls = list(cn_urls)
        elif route_mode == ROUTE_GLOBAL:
            urls = list(global_urls)
        elif prefer_global:
            urls = list(global_urls) + list(cn_urls)
        else:
            urls = list(cn_urls) + list(global_urls)
        fetched = False
        for url in urls:
            try:
                resp = requests.get(url, headers={"User-Agent": _USER_AGENT}, timeout=(8, 20))
                if resp.status_code == 200 and resp.content.strip():
                    dest.write_bytes(resp.content)
                    fetched = True
                    break
            except Exception:
                continue
        if not fetched and fallback_text:
            dest.write_text(fallback_text, encoding="utf-8")
            if log_cb:
                log_cb(f"[模型] 已自动写入离线配套配置: {dest.name}")


def download_model(
    model_id: str,
    models_dir: str | Path,
    route_mode: str = ROUTE_AUTO,
    progress_cb: Optional[ProgressCallback] = None,
    log_cb: Optional[LogCallback] = None,
    cancel_event: Optional[threading.Event] = None,
    candidate_urls: Optional[List[Tuple[str, str]]] = None,
) -> Path:
    """下载并校验指定模型权重，支持 HTTP Range 断点续传、多线路回退与 ZIP 自动解压。"""
    if model_id not in MODEL_SPECS:
        raise ValueError(f"未知的模型标识: {model_id}")

    spec = MODEL_SPECS[model_id]
    root = Path(models_dir)
    root.mkdir(parents=True, exist_ok=True)

    status = get_model_status(model_id, root)
    if spec.model_format == "builtin_pt":
        if status.is_ready:
            if log_cb:
                log_cb(f"[模型] {spec.short_name} 已随内核安装包内置就绪 ({status.ckpt_path.name})。")
            return status.ckpt_path
        raise FileNotFoundError(
            f"未检测到 {spec.short_name} 内置权重，请确认已按 requirements.txt 安装 transkun==2.0.1。"
        )

    if spec.requires_yaml and not status.yaml_exists:
        raise FileNotFoundError(
            f"缺少配套模型配置文件 {spec.yaml_filename}，请检查 models 目录是否完整。"
        )
    if status.is_ready:
        if log_cb:
            log_cb(f"[模型] {spec.filename} 已在本地就绪，无需重复下载。")
        return status.ckpt_path

    if status.ckpt_exists and not status.ckpt_valid:
        if log_cb:
            log_cb(f"[模型] 检测到损坏或残缺权重 {spec.filename}（{status.reason}），准备清理并重新下载。")
        try:
            if status.ckpt_path.is_dir():
                shutil.rmtree(status.ckpt_path, ignore_errors=True)
            elif status.ckpt_path.is_file():
                status.ckpt_path.unlink()
        except OSError:
            pass

    target_dir = get_model_target_dir(spec, root)
    target_dir.mkdir(parents=True, exist_ok=True)
    part_path = get_part_file_path(model_id, root)
    part_path.parent.mkdir(parents=True, exist_ok=True)

    if progress_cb:
        progress_cb(
            DownloadProgress(
                model_id=model_id,
                filename=spec.filename,
                downloaded_bytes=part_path.stat().st_size if part_path.is_file() else 0,
                total_bytes=spec.size_bytes,
                speed_bps=0.0,
                eta_seconds=None,
                route_label="测速探测",
                stage_text="正在探测可用下载线路...",
            )
        )

    candidates = list(candidate_urls) if candidate_urls is not None else build_candidate_urls(spec, route_mode=route_mode)
    if not candidates:
        raise RuntimeError(f"当前线路模式下没有可用的下载地址: {route_mode}")

    errors: List[str] = []
    headers_base = {"User-Agent": f"{_USER_AGENT} (Audio-Separator-Client)"}

    for idx, (route_label, url) in enumerate(candidates, start=1):
        if cancel_event and cancel_event.is_set():
            raise DownloadCancelledError("下载已由用户取消（已保留断点文件）。")

        resume_offset = part_path.stat().st_size if part_path.is_file() else 0
        if resume_offset >= spec.size_bytes:
            ok, _ = _validate_single_file(spec, part_path, verify_onnx=True)
            if ok:
                final_out = _finalize_downloaded_part(
                spec, part_path, status.ckpt_path, target_dir, root, route_mode, log_cb,
                prefer_global=(route_label == "官方源"),
            )
                if log_cb:
                    log_cb(f"[模型] 已从完整缓存恢复并就绪: {spec.filename}")
                return final_out
            part_path.unlink(missing_ok=True)
            resume_offset = 0

        req_headers = dict(headers_base)
        if resume_offset > 0:
            req_headers["Range"] = f"bytes={resume_offset}-"

        if log_cb:
            resume_note = f"（从 {resume_offset / (1024 * 1024):.1f} MB 处续传）" if resume_offset > 0 else ""
            log_cb(f"[下载 {idx}/{len(candidates)}] 正在连接 {route_label}{resume_note}: {url}")

        try:
            with requests.get(
                url,
                headers=req_headers,
                stream=True,
                allow_redirects=True,
                timeout=(15, 45),
            ) as resp:
                if resp.status_code == 416:
                    part_path.unlink(missing_ok=True)
                    resume_offset = 0
                    resp.close()
                    with requests.get(
                        url,
                        headers=headers_base,
                        stream=True,
                        allow_redirects=True,
                        timeout=(15, 45),
                    ) as full_resp:
                        full_resp.raise_for_status()
                        _stream_to_part(
                            full_resp,
                            part_path,
                            resume_offset=0,
                            spec=spec,
                            route_label=route_label,
                            progress_cb=progress_cb,
                            cancel_event=cancel_event,
                        )
                elif resp.status_code in (200, 206):
                    effective_offset = resume_offset if resp.status_code == 206 else 0
                    if resp.status_code == 200 and resume_offset > 0:
                        part_path.unlink(missing_ok=True)
                    _stream_to_part(
                        resp,
                        part_path,
                        resume_offset=effective_offset,
                        spec=spec,
                        route_label=route_label,
                        progress_cb=progress_cb,
                        cancel_event=cancel_event,
                    )
                else:
                    resp.raise_for_status()

            is_valid, reason = _validate_single_file(spec, part_path, verify_onnx=True)
            if not is_valid:
                part_path.unlink(missing_ok=True)
                raise RuntimeError(f"下载内容校验未通过: {reason}")

            final_out = _finalize_downloaded_part(
                spec, part_path, status.ckpt_path, target_dir, root, route_mode, log_cb,
                prefer_global=(route_label == "官方源"),
            )
            if progress_cb:
                final_size = final_out.stat().st_size if final_out.is_file() else spec.size_bytes
                progress_cb(
                    DownloadProgress(
                        model_id=model_id,
                        filename=spec.filename,
                        downloaded_bytes=final_size,
                        total_bytes=final_size,
                        speed_bps=0.0,
                        eta_seconds=0.0,
                        route_label=route_label,
                        stage_text="下载完成并校验通过",
                    )
                )
            if log_cb:
                log_cb(f"[模型] {spec.short_name} ({spec.filename}) 下载完成并已通过结构校验。")
            return final_out

        except DownloadCancelledError:
            raise
        except Exception as exc:
            err_msg = f"{route_label} 失败: {exc}"
            errors.append(err_msg)
            if log_cb:
                log_cb(f"[警告] {err_msg}")

    raise RuntimeError(
        f"模型 {spec.filename} 下载失败，所有候选线路均未成功：\n" + "\n".join(errors)
    )


def _finalize_downloaded_part(
    spec: ModelSpec,
    part_path: Path,
    dest_path: Path,
    target_dir: Path,
    models_root: Path,
    route_mode: str,
    log_cb: Optional[LogCallback],
    *,
    prefer_global: bool = False,
) -> Path:
    """将校验合格的 .part 文件原子部署为最终可用的模型路径。"""
    if spec.model_format == "zip_onnx":
        extracted = _extract_zip_onnx_archive(part_path, target_dir, spec, verify_sessions=True)
        part_path.unlink(missing_ok=True)
        return extracted

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    os.replace(part_path, dest_path)

    if spec.model_format == "safetensors":
        _ensure_companion_files(spec, target_dir, route_mode, log_cb, prefer_global=prefer_global)

    if spec.category == CATEGORY_SEPARATION:
        auto_register_models(models_root)
    return dest_path


def _stream_to_part(
    resp: requests.Response,
    part_path: Path,
    resume_offset: int,
    spec: ModelSpec,
    route_label: str,
    progress_cb: Optional[ProgressCallback],
    cancel_event: Optional[threading.Event],
) -> None:
    """将 HTTP 流分块写入 .part 文件，并按固定节流周期回调进度与瞬时速率。"""
    total_bytes = _parse_total_bytes(resp, resume_offset, spec.size_bytes)
    downloaded = resume_offset
    mode = "ab" if resume_offset > 0 else "wb"

    start_time = time.monotonic()
    bytes_since_start = 0
    last_emit = 0.0

    with open(part_path, mode) as fh:
        for chunk in resp.iter_content(chunk_size=262_144):
            if cancel_event and cancel_event.is_set():
                fh.flush()
                raise DownloadCancelledError("下载已由用户取消（已保留断点文件）。")
            if not chunk:
                continue

            fh.write(chunk)
            chunk_len = len(chunk)
            downloaded += chunk_len
            bytes_since_start += chunk_len

            now = time.monotonic()
            if progress_cb and (now - last_emit >= 0.15 or downloaded >= total_bytes):
                elapsed = max(now - start_time, 0.05)
                speed_bps = bytes_since_start / elapsed
                remaining = max(total_bytes - downloaded, 0)
                eta = (remaining / speed_bps) if speed_bps > 1024 else None
                progress_cb(
                    DownloadProgress(
                        model_id=spec.model_id,
                        filename=spec.filename,
                        downloaded_bytes=downloaded,
                        total_bytes=total_bytes,
                        speed_bps=speed_bps,
                        eta_seconds=eta,
                        route_label=route_label,
                        stage_text="正在下载...",
                    )
                )
                last_emit = now


def match_model_id_for_file(file_path: str | Path, target_model_id: Optional[str] = None) -> Optional[str]:
    """根据文件名、safetensors 头部维度或用户指定目标匹配对应的内置模型 ID。"""
    src = Path(file_path)
    lower_name = src.name.lower()

    # 若拖入文件名为 model.safetensors（各尺寸 MuScriptor 通用名），优先用目标或张量维度区分
    if lower_name == "model.safetensors":
        if target_model_id in MODEL_SPECS and MODEL_SPECS[target_model_id].model_format == "safetensors":
            return target_model_id
        if src.is_file():
            for mid, spec in MODEL_SPECS.items():
                if spec.sha256 and src.stat().st_size == spec.size_bytes:
                    return mid
        detected = inspect_muscriptor_safetensors_variant(src)
        if detected:
            return detected

    if lower_name in IMPORT_FILENAME_ALIASES:
        return IMPORT_FILENAME_ALIASES[lower_name]

    for mid in ALL_ASSET_ORDER:
        spec = MODEL_SPECS[mid]
        if lower_name == spec.filename.lower() and lower_name != "model.safetensors":
            return mid

    if lower_name.endswith(".safetensors"):
        detected = inspect_muscriptor_safetensors_variant(src)
        if detected:
            return detected

    if target_model_id and target_model_id in MODEL_SPECS:
        spec = MODEL_SPECS[target_model_id]
        ext_map = {
            "ckpt": (".ckpt",),
            "builtin_pt": (".pt", ".ckpt"),
            "onnx": (".onnx",),
            "zip_onnx": (".zip",),
            "safetensors": (".safetensors",),
            "soundfont": (".sf3", ".sf2", ".dls"),
        }
        allowed_exts = ext_map.get(spec.model_format, (".ckpt",))
        if lower_name.endswith(allowed_exts):
            return target_model_id

    return None


def import_custom_soundfont_file(source_path: str | Path, models_dir: str | Path) -> Path:
    """校验并将用户自定义 .sf2 / .sf3 / .dls 音源原子导入至 models/soundfonts 目录。"""
    src = Path(source_path)
    if not src.is_file():
        raise FileNotFoundError(f"找不到音源文件: {src}")
    if src.suffix.lower() not in (".sf3", ".sf2", ".dls"):
        raise ValueError(f"不支持的音源格式 “{src.suffix}”，仅支持 .sf3 / .sf2 / .dls。")

    ok, reason = validate_soundfont_file(src, min_size_bytes=4096)
    if not ok:
        raise ValueError(f"音源文件未通过 RIFF/SoundFont 校验：{reason}")

    sf_dir = Path(models_dir) / "soundfonts"
    sf_dir.mkdir(parents=True, exist_ok=True)
    dest = sf_dir / src.name
    if src.resolve() != dest.resolve():
        part = sf_dir / f"{src.name}.import_part"
        try:
            shutil.copy2(src, part)
            os.replace(part, dest)
        finally:
            part.unlink(missing_ok=True)
    return dest


def import_local_model_file(
    source_path: str | Path,
    models_dir: str | Path,
    target_model_id: Optional[str] = None,
) -> Tuple[ModelSpec, Path]:
    """将网盘手工下载的模型文件（.ckpt / .onnx / .safetensors / .zip）校验并原子归位到 models 目录。"""
    src = Path(source_path)
    if not src.is_file():
        raise FileNotFoundError(f"找不到源文件: {src}")

    matched_id = match_model_id_for_file(src, target_model_id=target_model_id)
    if not matched_id:
        expected_names = "、".join(
            f"{MODEL_SPECS[k].short_name}({MODEL_SPECS[k].filename})"
            for k in ALL_MODEL_ORDER
            if MODEL_SPECS[k].model_format != "builtin_pt"
        )
        raise ValueError(
            f"无法识别模型文件名 “{src.name}”。请导入受支持的权重或压缩包：\n{expected_names}"
        )

    spec = MODEL_SPECS[matched_id]
    ok, reason = _validate_single_file(spec, src, verify_onnx=True)
    if not ok:
        raise ValueError(f"导入的模型文件未通过完整性校验（{spec.short_name}）：{reason}")

    root = Path(models_dir)
    root.mkdir(parents=True, exist_ok=True)
    if spec.requires_yaml:
        yaml_path = root / spec.yaml_filename
        if not yaml_path.is_file():
            raise FileNotFoundError(f"缺少配置文件 {spec.yaml_filename}，请确保程序包完整解压。")

    target_dir = get_model_target_dir(spec, root)
    target_dir.mkdir(parents=True, exist_ok=True)

    if spec.model_format == "zip_onnx":
        dest_dir = _extract_zip_onnx_archive(src, target_dir, spec, verify_sessions=True)
        return spec, dest_dir

    dest_path = target_dir / spec.filename
    if src.resolve() != dest_path.resolve():
        part_path = target_dir / f"{spec.filename}.import_part"
        try:
            shutil.copy2(src, part_path)
            os.replace(part_path, dest_path)
        finally:
            part_path.unlink(missing_ok=True)

    for filename, _, _, offline_text in spec.companion_files:
        cfg_file = target_dir / filename
        if offline_text and not cfg_file.is_file():
            cfg_file.write_text(offline_text, encoding="utf-8")

    if spec.category == CATEGORY_SEPARATION:
        auto_register_models(root)
    return spec, dest_path


def rescan_and_mount_local_assets(models_dir: str | Path) -> Tuple[List[str], List[str]]:
    """扫描 models 根目录及常见子目录中用户自行放入的原始模型/音源文件，自动校验、归位并注册。

    用户从网盘下载缺失资源后只需保持原始文件名不变直接放入 models/ 目录，
    点击界面「刷新装载」即可自动识别、解压 ZIP 套件、补齐配置并启用。

    Returns:
        (mounted_labels, error_messages)
    """
    root = Path(models_dir)
    root.mkdir(parents=True, exist_ok=True)
    mounted: List[str] = []
    errors: List[str] = []

    # 扫描 models/ 根目录及 models/midi/ 中尚未归位的候选文件
    scan_dirs = [root]
    midi_dir = root / "midi"
    if midi_dir.is_dir():
        scan_dirs.append(midi_dir)

    supported_exts = {".ckpt", ".onnx", ".safetensors", ".pt", ".zip", ".sf3", ".sf2", ".dls"}
    for folder in scan_dirs:
        try:
            entries = sorted(folder.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue
        for fp in entries:
            if not fp.is_file():
                continue
            ext = fp.suffix.lower()
            if ext not in supported_exts:
                continue

            matched_id = match_model_id_for_file(fp, target_model_id=None)
            if matched_id is not None:
                spec = MODEL_SPECS[matched_id]
                expected_dest = get_model_target_dir(spec, root) / spec.filename
                # 若已在规范位置且有效则跳过移动，仅针对错放位置或 ZIP 套件做自动归位/解压
                if spec.model_format == "zip_onnx":
                    if get_model_status(matched_id, root).is_ready:
                        continue
                    try:
                        import_local_model_file(fp, root, target_model_id=matched_id)
                        mounted.append(f"{spec.short_name} ({fp.name})")
                    except Exception as exc:
                        errors.append(f"{fp.name}: {exc}")
                    continue

                try:
                    already_in_place = fp.resolve() == expected_dest.resolve()
                except OSError:
                    already_in_place = False

                if not already_in_place:
                    try:
                        import_local_model_file(fp, root, target_model_id=matched_id)
                        # 原位置若在 models 根目录冗余副本，归位成功后清理以避免重复占用磁盘
                        if fp.parent.resolve() == root.resolve() and fp.resolve() != expected_dest.resolve():
                            fp.unlink(missing_ok=True)
                        mounted.append(f"{spec.short_name} ({spec.filename})")
                    except Exception as exc:
                        errors.append(f"{fp.name}: {exc}")
                continue

            # 未匹配内置名但属于自定义 SoundFont 且放在 models 根目录 -> 自动移入 models/soundfonts/
            if ext in (".sf3", ".sf2", ".dls") and folder.resolve() == root.resolve():
                try:
                    dest = import_custom_soundfont_file(fp, root)
                    if fp.resolve() != dest.resolve():
                        fp.unlink(missing_ok=True)
                    mounted.append(f"自定义音源 ({dest.name})")
                except Exception as exc:
                    errors.append(f"{fp.name}: {exc}")

    auto_register_models(root)
    return mounted, errors


def _dir_size_bytes(path: Path) -> int:
    total = 0
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    if path.is_dir():
        for item in path.rglob("*"):
            if item.is_file():
                try:
                    total += item.stat().st_size
                except OSError:
                    pass
    return total


def delete_model_asset(model_id: str, models_dir: str | Path) -> Tuple[bool, str]:
    """安全删除指定模型变体的本地权重、伴生文件与断点缓存（保留公共配置 YAML）。"""
    if model_id not in MODEL_SPECS:
        return False, f"未知模型 ID：{model_id}"

    spec = MODEL_SPECS[model_id]
    if spec.model_format == "builtin_pt":
        return False, f"{spec.short_name} 为随程序内置权重，不支持删除。"

    root = Path(models_dir).resolve()
    target_dir = get_model_target_dir(spec, root).resolve()
    protected_dirs = {
        root,
        (root / "midi").resolve(),
        (root / "soundfonts").resolve(),
    }

    freed_bytes = 0
    removed_any = False

    def _is_within_root(p: Path) -> bool:
        try:
            p.resolve().relative_to(root)
            return True
        except ValueError:
            return False

    # 1. 清理断点缓存 .part
    part_path = get_part_file_path(model_id, root)
    if part_path.is_file() and _is_within_root(part_path):
        freed_bytes += _dir_size_bytes(part_path)
        part_path.unlink(missing_ok=True)
        removed_any = True

    # 2. 按模型存储类型删除本体与专属伴生文件
    if spec.model_format == "zip_onnx":
        if target_dir.is_dir() and target_dir not in protected_dirs and _is_within_root(target_dir):
            freed_bytes += _dir_size_bytes(target_dir)
            shutil.rmtree(target_dir)
            removed_any = True
    else:
        main_file = target_dir / spec.filename
        if main_file.is_file() and _is_within_root(main_file):
            freed_bytes += _dir_size_bytes(main_file)
            main_file.unlink(missing_ok=True)
            removed_any = True

        # 仅在独立专属子目录内清理伴生文件（如 muscriptor-small/config.json）
        if target_dir not in protected_dirs and _is_within_root(target_dir):
            for comp_name, *_ in spec.companion_files:
                comp_path = target_dir / comp_name
                if comp_path.is_file() and _is_within_root(comp_path):
                    freed_bytes += _dir_size_bytes(comp_path)
                    comp_path.unlink(missing_ok=True)
                    removed_any = True
            # 若专属子目录已空，顺手清理空目录
            if target_dir.is_dir():
                try:
                    if not any(target_dir.iterdir()):
                        target_dir.rmdir()
                except OSError:
                    pass

    # 3. 若该变体曾被设为工作默认，自动清除失效偏好
    grp = find_group_for_model(model_id)
    if grp is not None:
        prefs = load_preferred_variants(root)
        if prefs.get(grp.group_id) == model_id:
            save_preferred_variant(root, grp.group_id, None)

    if not removed_any:
        return False, f"本地未找到 {spec.short_name} 的可删除文件。"

    if freed_bytes >= 1024 ** 3:
        freed_text = f"{freed_bytes / (1024 ** 3):.2f} GB"
    elif freed_bytes >= 1024 * 1024:
        freed_text = f"{freed_bytes / (1024 * 1024):.1f} MB"
    else:
        freed_text = f"{max(1, round(freed_bytes / 1024))} KB"
    return True, f"已删除 {spec.short_name}（释放约 {freed_text}）"
