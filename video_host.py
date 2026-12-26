"""
文件中转上传 —— 把本地视频换成公开链接。

为什么需要：部分模型（如智谱 GLM）的 video_url 只接受**公网可访问的 URL**，
不接受 base64 data URI。这里把本地文件上传到 filehost2 / 0x0.st 类服务换取 URL。

支持站点：
  - litterbox（默认，catbox 临时存储，24h，单文件 1GB）
  - 任何自建 filehost2 / catbox 实例（可配 upload_hosts）

v1.20.0：x0.at 实测直连/代理全部失败（ConnectTimeout / RemoteProtocolError），
已从默认 hosts 移除（代码仍兼容自定义 filehost2 主机）；新增失败熔断与连接超时收紧。

响应校验：必须是单行 http(s) URL；否则视为失败（服务端出错时会返回提示文本）。
"""
from __future__ import annotations

import asyncio
import re
import time
from pathlib import Path

import httpx

URL_RE = re.compile(r"^https?://\S+$")

DEFAULT_HOST = "https://litterbox.catbox.moe"
# 默认上传源：只留 litterbox（实测可用，~2.5MB/s）。
# x0.at 实测直连 ConnectTimeout / 代理 RemoteProtocolError，已移出默认（可自行配回）。
DEFAULT_HOSTS = ["https://litterbox.catbox.moe"]

# 失败熔断：某 host 连续失败后，一段时间内不再尝试（避免每次分析都白等）
CIRCUIT_BREAK_SEC = 600.0
_CIRCUIT: dict = {}          # host -> 解封时间戳
CONNECT_TIMEOUT = 6.0        # 连接超时（原 20s）
MAX_UPLOAD_SEC = 60.0        # 单 host 上传总时限上限（原 300s）


def _circuit_blocked(host: str) -> bool:
    until = _CIRCUIT.get(host)
    if not until:
        return False
    if time.time() >= until:
        _CIRCUIT.pop(host, None)
        return False
    return True


def _circuit_trip(host: str) -> None:
    _CIRCUIT[host] = time.time() + CIRCUIT_BREAK_SEC


def _circuit_ok(host: str) -> None:
    _CIRCUIT.pop(host, None)

MIME_BY_EXT = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".m4v": "video/x-m4v",
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
    ".avi": "video/x-msvideo",
    ".flv": "video/x-flv",
    ".ts": "video/mp2t",
    ".wmv": "video/x-ms-wmv",
}

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")


class UploadError(Exception):
    pass


def detect_kind(host: str) -> str:
    """按域名识别服务类型（决定 API 路径与字段名）。

    - filehost2：x0.at / 0x0.st / 自建实例 → POST / 字段 file
    - litterbox：catbox 的临时存储 → POST /resources/internals/api.php 字段 fileToUpload
    - catbox：catbox 的永久存储 → POST /user/api.php 字段 fileToUpload
    """
    h = (host or "").lower()
    if "litterbox.catbox.moe" in h:
        return "litterbox"
    if "catbox.moe" in h:
        return "catbox"
    return "filehost2"


def guess_mime(path: str) -> str:
    return MIME_BY_EXT.get(Path(path).suffix.lower(), "application/octet-stream")


def _normalize_host(host: str) -> str:
    host = (host or DEFAULT_HOST).strip().rstrip("/")
    if not host.startswith(("http://", "https://")):
        host = "https://" + host
    return host


async def upload_file(path: str, host: str = DEFAULT_HOST, *,
                      timeout: float = 300.0, keep_name: bool = True,
                      use_proxy: bool = False, litterbox_time: str = "24h") -> str:
    """上传文件到文件托管服务，返回公开 URL。

    :param path: 本地文件路径
    :param host: 上传服务地址（x0.at / 0x0.st / filehost2 / litterbox / catbox）
    :param timeout: 读写超时（大文件要放宽）
    :param keep_name: 是否让链接保留原文件名（仅 filehost2 类支持）
    :param use_proxy: 是否使用环境变量里的 HTTP 代理
    :param litterbox_time: litterbox 保留时长（1h/12h/24h/72h）
    :raises UploadError: 文件问题 / 网络失败 / 返回内容不是 URL
    """
    p = Path(path)
    if not p.is_file():
        raise UploadError(f"文件不存在: {path}")
    if p.stat().st_size == 0:
        raise UploadError(f"文件为空: {path}")

    host = _normalize_host(host)
    kind = detect_kind(host)
    if kind == "filehost2":
        url = host + "/"
        field, form = "file", ({"keep_name": "1"} if keep_name else None)
    elif kind == "litterbox":
        url = host + "/resources/internals/api.php"
        field, form = "fileToUpload", {"reqtype": "fileupload", "time": litterbox_time}
    else:  # catbox
        url = host + "/user/api.php"
        field, form = "fileToUpload", {"reqtype": "fileupload"}

    timeout = min(float(timeout or MAX_UPLOAD_SEC), MAX_UPLOAD_SEC)
    tmo = httpx.Timeout(connect=CONNECT_TIMEOUT, read=timeout, write=timeout, pool=CONNECT_TIMEOUT)
    headers = {"User-Agent": UA}

    async def _post(use_env_proxy: bool):
        raw = await asyncio.to_thread(p.read_bytes)   # 读盘放线程，避免大视频阻塞事件循环
        files = {field: (p.name, raw, guess_mime(str(p)))}
        async with httpx.AsyncClient(headers=headers, timeout=tmo, follow_redirects=True,
                                     trust_env=use_env_proxy) as c:
            return await c.post(url, data=form, files=files)

    last_err = None
    # 先按配置直连/走代理；失败再换另一种方式试一次
    for flag in ([use_proxy] if use_proxy else [False, True]):
        try:
            resp = await _post(flag)
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            continue
        body = (resp.text or "").strip()
        if resp.status_code != 200:
            last_err = f"HTTP {resp.status_code}: {body[:160]}"
            continue
        if not URL_RE.match(body):
            last_err = f"返回内容不是 URL: {body[:160]}"
            continue
        return body

    raise UploadError(f"上传失败（{host}）: {last_err}")


async def upload_to_any(path: str, hosts, **kwargs) -> tuple:
    """依次尝试多个上传源，返回 (url, 成功的 host)。

    全部失败时抛 UploadError（含每个源的失败原因）。
    """
    if isinstance(hosts, str):
        hosts = [hosts]
    hosts = [_normalize_host(h) for h in (hosts or []) if str(h).strip()] or list(DEFAULT_HOSTS)
    errs = []
    for h in hosts:
        if _circuit_blocked(h):
            errs.append(f"{h}: 熔断中（{CIRCUIT_BREAK_SEC:.0f}s 内不再尝试）")
            continue
        try:
            url = await upload_file(path, h, **kwargs)
            _circuit_ok(h)
            return url, h
        except UploadError as e:
            errs.append(f"{h}: {e}")
            _circuit_trip(h)
        except Exception as e:
            errs.append(f"{h}: {type(e).__name__}: {e}")
            _circuit_trip(h)
    raise UploadError("全部上传源失败 → " + " | ".join(errs))
