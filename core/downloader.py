"""多线路断点续传模型下载器与本地网盘权重导入工具。"""

from __future__ import annotations

import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import requests

from core.model_catalog import (
    MODEL_SPECS,
    ModelSpec,
    auto_register_models,
    get_model_status,
    validate_ckpt_file,
)


ROUTE_AUTO = "auto"
ROUTE_CN_MIRROR = "cn_mirror"
ROUTE_GLOBAL = "global"

ROUTE_LABELS = {
    ROUTE_AUTO: "智能双线（自动测速与回退）",
    ROUTE_CN_MIRROR: "国内镜像优先（hf-mirror.com）",
    ROUTE_GLOBAL: "海外官方源（huggingface.co）",
}

# 手动导入时可自动识别的文件名别名
IMPORT_FILENAME_ALIASES = {
    "bs_roformer_karaoke_anvuew.ckpt": "karaoke_anvuew",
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


def _head_latency(url: str, timeout: float = 4.0) -> Optional[float]:
    """探测单个地址的连通性与响应耗时（秒），不可用时返回 None。"""
    headers = {"User-Agent": "RoFormer-GUI/2.0"}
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


def build_candidate_urls(spec: ModelSpec, route_mode: str = ROUTE_AUTO) -> List[Tuple[str, str]]:
    """根据用户选择的网络路线生成有序候选下载列表 [(线路标签, URL), ...]。"""
    cn_entries = [("国内镜像 hf-mirror", url) for url in spec.cn_urls]
    global_entries = [("官方源 huggingface.co", url) for url in spec.global_urls]

    if route_mode == ROUTE_CN_MIRROR:
        return cn_entries
    if route_mode == ROUTE_GLOBAL:
        return global_entries

    # 智能双线模式：并发快速探测双端延迟，响应更快的一方排在最前，另一方作为自动回退
    cn_probe = spec.cn_urls[0] if spec.cn_urls else ""
    global_probe = spec.global_urls[0] if spec.global_urls else ""

    cn_rtt: Optional[float] = None
    global_rtt: Optional[float] = None
    with ThreadPoolExecutor(max_workers=2) as pool:
        cn_future = pool.submit(_head_latency, cn_probe) if cn_probe else None
        global_future = pool.submit(_head_latency, global_probe) if global_probe else None
        cn_rtt = cn_future.result() if cn_future else None
        global_rtt = global_future.result() if global_future else None

    if global_rtt is not None and (cn_rtt is None or global_rtt + 0.15 < cn_rtt):
        return global_entries + cn_entries
    return cn_entries + global_entries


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


def download_model(
    model_id: str,
    models_dir: str | Path,
    route_mode: str = ROUTE_AUTO,
    progress_cb: Optional[ProgressCallback] = None,
    log_cb: Optional[LogCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Path:
    """下载并校验指定模型权重，支持 HTTP Range 断点续传与多线路回退。"""
    if model_id not in MODEL_SPECS:
        raise ValueError(f"未知的模型标识: {model_id}")

    spec = MODEL_SPECS[model_id]
    root = Path(models_dir)
    root.mkdir(parents=True, exist_ok=True)

    status = get_model_status(model_id, root)
    if not status.yaml_exists:
        raise FileNotFoundError(
            f"缺少配套模型配置文件 {spec.yaml_filename}，请检查 models 目录是否完整。"
        )
    if status.is_ready:
        if log_cb:
            log_cb(f"[模型] {spec.filename} 已在本地就绪，无需重复下载。")
        return status.ckpt_path

    if status.ckpt_exists and not status.ckpt_valid:
        if log_cb:
            log_cb(f"[模型] 检测到损坏权重 {spec.filename}（{status.reason}），准备清理并重新下载。")
        try:
            status.ckpt_path.unlink()
        except OSError:
            pass

    part_path = root / f"{spec.filename}.part"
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

    candidates = build_candidate_urls(spec, route_mode=route_mode)
    if not candidates:
        raise RuntimeError(f"当前线路模式下没有可用的下载地址: {route_mode}")

    errors: List[str] = []
    headers_base = {"User-Agent": "RoFormer-GUI/2.0 (Audio-Separator-Client)"}

    for idx, (route_label, url) in enumerate(candidates, start=1):
        if cancel_event and cancel_event.is_set():
            raise DownloadCancelledError("下载已由用户取消（已保留断点文件）。")

        resume_offset = part_path.stat().st_size if part_path.is_file() else 0
        if resume_offset >= spec.size_bytes:
            # 断点文件已达到预期大小时先尝试直接校验，避免重复下载
            ok, _ = validate_ckpt_file(part_path, min_size_bytes=spec.min_size_bytes, require_zip=True)
            if ok:
                os.replace(part_path, status.ckpt_path)
                auto_register_models(root)
                if log_cb:
                    log_cb(f"[模型] 已从完整缓存恢复并就绪: {spec.filename}")
                return status.ckpt_path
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
                    # Range 超出范围时重置临时文件后重试一次全量拉取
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

            is_valid, reason = validate_ckpt_file(
                part_path, min_size_bytes=spec.min_size_bytes, require_zip=True
            )
            if not is_valid:
                part_path.unlink(missing_ok=True)
                raise RuntimeError(f"下载内容校验未通过: {reason}")

            os.replace(part_path, status.ckpt_path)
            auto_register_models(root)
            if progress_cb:
                final_size = status.ckpt_path.stat().st_size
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
                log_cb(f"[模型] {spec.filename} 下载完成并已通过结构校验。")
            return status.ckpt_path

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
    """根据文件名或用户指定目标匹配对应的内置模型 ID。"""
    name = Path(file_path).name
    lower_name = name.lower()

    for mid, spec in MODEL_SPECS.items():
        if lower_name == spec.filename.lower():
            return mid

    if lower_name in IMPORT_FILENAME_ALIASES:
        return IMPORT_FILENAME_ALIASES[lower_name]

    if target_model_id and target_model_id in MODEL_SPECS and lower_name.endswith(".ckpt"):
        return target_model_id

    return None


def import_local_model_file(
    source_path: str | Path,
    models_dir: str | Path,
    target_model_id: Optional[str] = None,
) -> Tuple[ModelSpec, Path]:
    """将网盘手工下载的 .ckpt 文件校验并原子复制到 models 目录。"""
    src = Path(source_path)
    if not src.is_file():
        raise FileNotFoundError(f"找不到源文件: {src}")

    matched_id = match_model_id_for_file(src, target_model_id=target_model_id)
    if not matched_id:
        expected_names = "、".join(MODEL_SPECS[k].filename for k in MODEL_SPECS)
        raise ValueError(
            f"无法识别模型文件名 “{src.name}”。请导入以下受支持的权重文件之一：\n{expected_names}"
        )

    spec = MODEL_SPECS[matched_id]
    ok, reason = validate_ckpt_file(src, min_size_bytes=spec.min_size_bytes, require_zip=True)
    if not ok:
        raise ValueError(f"导入的模型文件未通过完整性校验（{spec.filename}）：{reason}")

    root = Path(models_dir)
    root.mkdir(parents=True, exist_ok=True)
    yaml_path = root / spec.yaml_filename
    if not yaml_path.is_file():
        raise FileNotFoundError(f"缺少配置文件 {spec.yaml_filename}，请确保程序包完整解压。")

    dest_path = root / spec.filename
    if src.resolve() != dest_path.resolve():
        part_path = root / f"{spec.filename}.import_part"
        try:
            shutil.copy2(src, part_path)
            os.replace(part_path, dest_path)
        finally:
            part_path.unlink(missing_ok=True)

    auto_register_models(root)
    return spec, dest_path
