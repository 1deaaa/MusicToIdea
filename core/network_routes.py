"""模型和源码包共用的 HTTP 小样本测速。"""

import time
from typing import Any, Dict

import requests

_USER_AGENT = "Music2Idea/2.1"


def probe_route_metrics(url: str, timeout: float = 4.5, sample_bytes: int = 524_288,
                        *, signature: bytes = b"", allow_redirects: bool = True) -> Dict[str, Any]:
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
            allow_redirects=allow_redirects,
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
                    if not downloaded and signature and not chunk.startswith(signature):
                        metrics["reachable"] = False
                        return metrics
                    downloaded += len(chunk)
                    elapsed = max(time.monotonic() - transfer_start, 0.005)
                    metrics["sample_bytes"] = downloaded
                    metrics["speed_bps"] = downloaded / elapsed
                    if downloaded >= sample_bytes or elapsed >= timeout:
                        break
    except requests.RequestException:
        if signature:
            metrics["reachable"] = False
    return metrics
