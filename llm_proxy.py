"""
LLM 代理 — 多模型路由 + API 调用

每组模型固定 mode（native / frames），API Key 直接传入，
并支持自定义额外请求头（extra_headers）与额外请求体（extra_body）。

v1.20.0 起：
  - 所有调用带 429/5xx/超时 退避重试（第三方中转常见 502 "accounts exhausted"）
  - Gemini 第三方中转**自动适配**：先试 OpenAI 兼容 video_url，失败/假成功再试原生
    generateContent（按 base_url+model 记住成功路径，下次直接走对的那条）
  - 假成功校验：视频请求的 prompt_tokens 明显过低 → 判定服务端忽略了视频 → 换下一条
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import urllib.parse

from openai import AsyncOpenAI

# 原生视频模式的大小上限（base64 后约 ×1.33，多数厂商请求体限制在几十 MB）
NATIVE_MAX_MB = 20
# 原生音频模式的上限：音频体积小得多，但不少厂商对 input_audio 同样有请求体限制
AUDIO_MAX_MB = 20

# 扩展名 → input_audio.format（OpenAI 兼容字段；厂商支持的格式各不相同）
AUDIO_FORMAT_BY_EXT = {
    ".mp3": "mp3", ".wav": "wav", ".m4a": "m4a", ".aac": "aac",
    ".ogg": "ogg", ".oga": "ogg", ".opus": "opus", ".flac": "flac",
    ".amr": "amr", ".webm": "webm", ".mp4": "m4a", ".weba": "webm",
}
# 扩展名 → MIME（Gemini inline_data 用）
AUDIO_MIME_BY_EXT = {
    ".mp3": "audio/mp3", ".wav": "audio/wav", ".m4a": "audio/mp4",
    ".aac": "audio/aac", ".ogg": "audio/ogg", ".oga": "audio/ogg",
    ".opus": "audio/opus", ".flac": "audio/flac", ".amr": "audio/amr",
    ".webm": "audio/webm", ".mp4": "audio/mp4", ".weba": "audio/webm",
}


def audio_format(path: str) -> str:
    return AUDIO_FORMAT_BY_EXT.get(os.path.splitext(str(path))[1].lower(), "mp3")


def audio_mime(path: str) -> str:
    return AUDIO_MIME_BY_EXT.get(os.path.splitext(str(path))[1].lower(), "audio/mp3")


def _as_dict(val) -> dict:
    """把配置里的 JSON 字段统一成 dict。

    KiraAI 的 json 字段可能以 dict 或字符串形式到达（取决于前端是否已解析），
    两种都要兼容；解析失败返回空 dict（不因为一个配置项写错就整个失败）。
    """
    if isinstance(val, dict):
        return dict(val)
    if isinstance(val, (list, tuple)):
        return {}
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
        except Exception:
            return {}
        return dict(parsed) if isinstance(parsed, dict) else {}
    return {}


class ModelProfile:
    """单组模型配置"""
    __slots__ = (
        "enabled", "group", "name", "api_base", "api_key",
        "mode", "priority", "max_video_sec", "label", "native_audio",
        "extra_headers", "extra_body", "max_inline_mb",
    )

    def __init__(self, group: int, enabled: bool, name: str,
                 api_base: str | None, api_key: str,
                 mode: str, priority: int, max_video_sec: int,
                 label: str = "",
                 native_audio: bool = False,
                 extra_headers: dict | None = None,
                 extra_body: dict | None = None,
                 max_inline_mb: float = NATIVE_MAX_MB):
        self.enabled = enabled
        self.group = group
        self.name = name
        self.api_base = api_base or None
        self.api_key = api_key or "sk-dummy"
        self.mode = mode
        self.priority = priority
        self.max_video_sec = max_video_sec
        self.label = (label or "").strip()   # 别名，供 bot 按名字指定（如 "Agnes"）
        # 该组模型是否自带音视频理解（能自己"听"）→ 决定要不要跑 ASR 转写
        self.native_audio = bool(native_audio)
        # 附加到每次请求的自定义头/体（OpenAI SDK 的 extra_headers / extra_body）
        self.extra_headers = extra_headers or {}
        self.extra_body = extra_body or {}
        # 内联(base64)上限 MB —— 由插件配置 native_base64_max_mb 覆盖（_load_cfg 里回填）
        try:
            self.max_inline_mb = float(max_inline_mb or NATIVE_MAX_MB)
        except (TypeError, ValueError):
            self.max_inline_mb = float(NATIVE_MAX_MB)

    @classmethod
    def from_cfg(cls, cfg: dict, group: int):
        """从插件配置读取模型组。

        KiraAI 传给插件的 cfg 是**嵌套**结构：
            {"section_model_1": {"enabled_1": true, "model_name_1": "...", ...}, ...}
        所以必须先取 section 再取字段（旧版直接取扁平键永远读不到）。
        """
        sec = cfg.get(f"section_model_{group}")
        if not isinstance(sec, dict):
            # 兼容扁平结构（老配置/测试夹具）
            sec = cfg if f"enabled_{group}" in cfg else {}
        enabled = sec.get(f"enabled_{group}", False)
        if not enabled:
            return None
        return cls(
            group=group, enabled=True,
            name=sec.get(f"model_name_{group}", ""),
            api_base=sec.get(f"api_base_{group}", ""),
            api_key=sec.get(f"api_key_{group}", ""),
            mode=sec.get(f"mode_{group}", "native"),
            priority=int(sec.get(f"priority_{group}", 9)),
            max_video_sec=int(sec.get(f"max_video_sec_{group}", 600)),
            label=str(sec.get(f"label_{group}", "") or ""),
            native_audio=bool(sec.get(f"native_audio_{group}", False)),
            extra_headers=_as_dict(sec.get(f"extra_headers_{group}")),
            extra_body=_as_dict(sec.get(f"extra_body_{group}")),
        )


def select_model(profiles: list[ModelProfile], duration: float,
                 default_group: str = "auto") -> ModelProfile | None:
    """按优先级升序选第一个时长匹配的"""
    if default_group and default_group != "auto":
        for p in profiles:
            if str(p.group) == default_group and p.enabled:
                return p
    for p in sorted(profiles, key=lambda x: x.priority):
        if duration <= p.max_video_sec:
            return p
    # 都不匹配时返回优先级最低的
    return min(profiles, key=lambda x: x.priority) if profiles else None


def build_meta(duration: float = 0, total_frames: int = 0,
               grid_count: int = 0, scene_count: int = 0,
               timestamps: list[float] = None) -> str:
    parts = ["【视频帧分析】以下是一段视频的关键帧拼图："]
    if duration > 0:
        parts.append(f"总时长: {duration:.1f}秒")
    if total_frames > 0:
        parts.append(f"采集帧: {total_frames}")
    if grid_count > 0:
        parts.append(f"拼图: {grid_count}张（按时间顺序）")
    if scene_count > 0:
        parts.append(f"场景变化: {scene_count}次")
    if timestamps:
        parts.append(f"帧时间: {_fts(timestamps[0])} ~ {_fts(timestamps[-1])}")
    parts.append("\n每帧左上角标注了：时间戳(MM:SS.mmm)、帧类型([I]关键帧/[S]场景切换/[P])、#帧序号。"
                 "拼图从左到右从上到下按时间排列。")
    return "\n".join(parts)


def _fts(s: float) -> str:
    m = int(s // 60)
    return f"{m:02d}:{s - m * 60:06.3f}"


def build_audio_meta(duration: float = 0, channels: int = 0,
                     sample_rate: int = 0, file_size_mb: float = 0) -> str:
    """纯音频的元信息行（与 build_meta 的视频口径区分开）。"""
    parts = ["【音频理解】以下是一段音频："]
    if duration > 0:
        parts.append(f"总时长: {duration:.1f}秒")
    if channels > 0:
        parts.append(f"声道: {channels}")
    if sample_rate > 0:
        parts.append(f"采样率: {sample_rate}Hz")
    if file_size_mb > 0:
        parts.append(f"体积: {file_size_mb:.1f}MB")
    return "\n".join(parts)


def _encode_media_file(media_path: str) -> str:
    with open(media_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


# ══════════════════════════════════════════════════════════════
#  重试 / 假成功校验 / 传输路径记忆
# ══════════════════════════════════════════════════════════════

class NativeCallError(RuntimeError):
    """原生调用失败（带 HTTP 状态码，便于判断是否可重试）。"""

    def __init__(self, msg: str, status_code: int | None = None):
        super().__init__(msg)
        self.status_code = status_code


def _is_transient_error(e: Exception) -> bool:
    """是否值得退避重试：429/5xx、连接/超时、以及中转常见的 overloaded/exhausted。"""
    status = getattr(e, "status_code", None)
    if status in (408, 409, 425, 429, 500, 502, 503, 504):
        return True
    name = type(e).__name__.lower()
    if any(k in name for k in ("timeout", "connection", "transport", "network")):
        return True
    try:
        import httpx as _httpx
        if isinstance(e, (_httpx.TimeoutException, _httpx.TransportError)):
            return True
    except Exception:
        pass
    low = str(e).lower()
    return any(k in low for k in ("overloaded", "exhausted", "try again",
                                  "temporarily unavailable", "rate limit",
                                  "timed out", "timeout"))


def _check_http_transient(r) -> None:
    """429/5xx → 抛带 status_code 的 NativeCallError，让 _with_retry 退避重试。"""
    try:
        code = int(getattr(r, "status_code", 0) or 0)
    except (TypeError, ValueError):
        return
    if code == 429 or code >= 500:
        raise NativeCallError(f"HTTP {code}: {str(getattr(r, 'text', ''))[:160]}", code)


async def _with_retry(fn, attempts: int = 3, base_delay: float = 1.0):
    """执行 fn；对瞬时错误最多重试 attempts 次（退避 1s、2s…）。"""
    last = None
    for i in range(attempts):
        try:
            return await fn()
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            last = e
            if i + 1 >= attempts or not _is_transient_error(e):
                raise
            await asyncio.sleep(base_delay * (i + 1))
    raise last  # pragma: no cover


def _check_video_tokens(prompt_tokens, duration) -> None:
    """假成功校验：视频请求的 prompt_tokens 低得离谱 → 服务端把视频丢了。

    实测（6 分钟 360p 视频）：GLM 30015 tokens；Gemini 中转 33054；
    被中转静默丢弃时只有 ~319（模型会胡编内容）。
    阈值取 max(400, 时长秒×15)，比实测最低值（~83 tokens/s）低 5 倍以上。
    """
    if not prompt_tokens or not duration:
        return
    try:
        pt = int(prompt_tokens)
        dur = float(duration)
    except (TypeError, ValueError):
        return
    if dur < 2:
        return
    floor = max(400, int(dur * 15))
    if pt < floor:
        raise NativeCallError(
            f"疑似服务端忽略了视频输入（prompt_tokens={pt} < {floor}，时长 {dur:.0f}s）")


def _check_audio_tokens(prompt_tokens, duration) -> None:
    """音频版假成功校验（很保守：时长秒×1，最低 20 —— 真实音频 ~26-32 tokens/s）。"""
    if not prompt_tokens or not duration:
        return
    try:
        pt = int(prompt_tokens)
        dur = float(duration)
    except (TypeError, ValueError):
        return
    if dur < 2:
        return
    floor = max(20, int(dur * 1))
    if pt < floor:
        raise NativeCallError(
            f"疑似服务端忽略了音频输入（prompt_tokens={pt} < {floor}，时长 {dur:.0f}s）")


# (api_base|model) → 上次成功的传输方式（"openai" / "gemini"）
_NATIVE_PATH_HINT: dict[str, str] = {}


def _profile_key(profile) -> str:
    return f"{(getattr(profile, 'api_base', '') or '').rstrip('/').lower()}|" \
           f"{(getattr(profile, 'name', '') or '').lower()}"


def _remember_native_path(profile, kind: str) -> None:
    _NATIVE_PATH_HINT[_profile_key(profile)] = kind
    if len(_NATIVE_PATH_HINT) > 64:
        for k in list(_NATIVE_PATH_HINT)[: len(_NATIVE_PATH_HINT) - 64]:
            _NATIVE_PATH_HINT.pop(k, None)


def _is_official_gemini(profile) -> bool:
    return "generativelanguage.googleapis.com" in (profile.api_base or "").lower()


def _looks_gemini(profile) -> bool:
    base = (profile.api_base or "").lower()
    name_l = (profile.name or "").lower()
    return ("generativelanguage" in base) or ("gemini" in name_l)


def _gemini_base(profile) -> str:
    """把 api_base 归一化成 Gemini 原生路径前缀（.../v1beta）。"""
    base = (profile.api_base or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
    if base.endswith("/openai"):
        base = base[: -len("/openai")]
    if base.endswith("/v1"):
        base = base[: -len("/v1")] + "/v1beta"
    if "/v1beta" not in base:
        base = base + "/v1beta"
    return base


def _gemini_url(profile) -> str:
    name = getattr(profile, "name", "") or ""
    return f"{_gemini_base(profile)}/models/{urllib.parse.quote(name, safe='/')}:generateContent"


# ══════════════════════════════════════════════════════════════
#  调用实现
# ══════════════════════════════════════════════════════════════

def _inline_limit(profile) -> float:
    """该模型组的内联上限（MB）：优先 profile.max_inline_mb（来自插件配置），否则默认 20。"""
    try:
        v = float(getattr(profile, "max_inline_mb", 0) or 0)
    except (TypeError, ValueError):
        v = 0
    return v if v > 0 else float(NATIVE_MAX_MB)


async def _gemini_native_call(profile, video_path: str, question: str,
                              default_prompt: str) -> tuple[str, int | None]:
    """Gemini 原生 generateContent（inline_data 视频）。返回 (文本, promptTokenCount)。"""
    import httpx
    size_mb = os.path.getsize(video_path) / (1024 * 1024)
    lim = _inline_limit(profile)
    if size_mb > lim:
        raise RuntimeError(
            f"视频 {size_mb:.1f}MB 超过 Gemini 内联上限 {lim:.0f}MB，已改用帧模式"
        )
    b64 = await asyncio.to_thread(_encode_media_file, video_path)
    url = _gemini_url(profile)
    payload = {
        "contents": [{
            "role": "user",
            "parts": [
                {"inline_data": {"mime_type": "video/mp4", "data": b64}},
                {"text": f"{default_prompt}\n\n{question}"},
            ],
        }],
    }
    headers = {"x-goog-api-key": profile.api_key, "Content-Type": "application/json"}
    headers.update(profile.extra_headers or {})

    async def _post():
        async with httpx.AsyncClient(timeout=300) as c:
            r = await c.post(url, json={**payload, **(profile.extra_body or {})},
                             headers=headers)
        _check_http_transient(r)
        return r

    r = await _with_retry(_post)
    if r.status_code != 200:
        raise NativeCallError(
            f"Gemini 原生调用失败 HTTP {r.status_code}: {r.text[:200]}", r.status_code)
    d = r.json()
    try:
        parts = d["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts) or "(无回复)"
    except Exception:
        raise RuntimeError(f"Gemini 返回格式异常: {str(d)[:200]}")
    tokens = None
    try:
        tokens = (d.get("usageMetadata") or {}).get("promptTokenCount")
    except Exception:
        tokens = None
    return text, tokens


async def analyze_gemini_native(profile: "ModelProfile", video_path: str,
                                 question: str, default_prompt: str) -> str:
    """Gemini 原生 generateContent（inline_data 传视频）——兼容入口，只返回文本。"""
    text, _tokens = await _gemini_native_call(profile, video_path, question, default_prompt)
    return text


async def _openai_native_call(profile, video_path: str, question: str,
                              default_prompt: str, video_url: str | None
                              ) -> tuple[str, int | None]:
    """OpenAI 兼容 video_url 调用。返回 (文本, prompt_tokens)。"""
    if video_url:
        url = video_url
    else:
        size_mb = os.path.getsize(video_path) / (1024 * 1024)
        lim = _inline_limit(profile)
        if size_mb > lim:
            raise RuntimeError(
                f"视频 {size_mb:.1f}MB 超过原生模式上限 {lim:.0f}MB（base64 后约 ×1.33），已改用帧模式"
            )
        b64 = await asyncio.to_thread(_encode_media_file, video_path)
        url = f"data:video/mp4;base64,{b64}"
    content = [
        {"type": "video_url", "video_url": {"url": url}},
        {"type": "text", "text": default_prompt + "\n\n" + question},
    ]

    async def _call():
        async with AsyncOpenAI(api_key=profile.api_key, base_url=profile.api_base) as client:
            return await client.chat.completions.create(
                model=profile.name,
                messages=[{"role": "user", "content": content}],
                timeout=300,
                extra_headers=profile.extra_headers or None,
                extra_body=profile.extra_body or None,
            )

    resp = await _with_retry(_call)
    text = resp.choices[0].message.content or "(无回复)"
    tokens = None
    try:
        usage = getattr(resp, "usage", None)
        tokens = getattr(usage, "prompt_tokens", None) if usage is not None else None
    except Exception:
        tokens = None
    return text, tokens


async def analyze_native(profile: ModelProfile, video_path: str,
                          question: str, default_prompt: str,
                          video_url: str | None = None,
                          duration: float = 0) -> str:
    """原生视频分析。

    video_url 给定时直接用该公网链接（模型自行拉流，不受本地体积限制）；
    否则把本地文件 base64 内联（受 NATIVE_MAX_MB 限制）。

    Gemini：
      - 官方端点（generativelanguage.googleapis.com）→ 原生 generateContent
        （官方 OpenAI 兼容层没有 video_url）。
      - 第三方中转 → **自动适配**：先试 OpenAI 兼容 video_url（实测很多中转支持），
        失败或「假成功」→ 再试原生 generateContent；成功路径按 (base, model) 记住。
    每条路径都做 prompt_tokens 假成功校验（防中转静默丢视频）。
    """
    # ⚠️ 硬约束：配置为 frames 的模型组**绝不能**走原生视频调用。
    if profile.mode != "native":
        raise RuntimeError(
            f"模型组「{profile.label or profile.name}」配置的是 {profile.mode} 模式，"
            f"不允许走原生视频调用（应走拼图帧模式）"
        )
    looks_gemini = _looks_gemini(profile)
    if looks_gemini and _is_official_gemini(profile):
        text, tokens = await _gemini_native_call(profile, video_path, question, default_prompt)
        _check_video_tokens(tokens, duration)
        return text

    kinds = ["openai"]
    if looks_gemini:
        kinds.append("gemini")
    hint = _NATIVE_PATH_HINT.get(_profile_key(profile))
    if hint in kinds:
        kinds.remove(hint)
        kinds.insert(0, hint)

    last_err: Exception | None = None
    for kind in kinds:
        try:
            if kind == "openai":
                text, tokens = await _openai_native_call(
                    profile, video_path, question, default_prompt, video_url)
            else:
                text, tokens = await _gemini_native_call(
                    profile, video_path, question, default_prompt)
            _check_video_tokens(tokens, duration)
            _remember_native_path(profile, kind)
            return text
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            last_err = e
    raise last_err if last_err else RuntimeError("native 调用失败")


async def _gemini_audio_call(profile: ModelProfile, audio_path: str,
                             question: str, default_prompt: str) -> tuple[str, int | None]:
    """Gemini 原生音频：generateContent + inline_data（audio/*）。返回 (文本, promptTokenCount)。"""
    import httpx
    b64 = await asyncio.to_thread(_encode_media_file, audio_path)
    url = _gemini_url(profile)
    payload = {
        "contents": [{
            "role": "user",
            "parts": [
                {"inline_data": {"mime_type": audio_mime(audio_path), "data": b64}},
                {"text": f"{default_prompt}\n\n{question}"},
            ],
        }],
    }
    headers = {"x-goog-api-key": profile.api_key, "Content-Type": "application/json"}
    headers.update(profile.extra_headers or {})

    async def _post():
        async with httpx.AsyncClient(timeout=300) as c:
            r = await c.post(url, json={**payload, **(profile.extra_body or {})},
                             headers=headers)
        _check_http_transient(r)
        return r

    r = await _with_retry(_post)
    if r.status_code != 200:
        raise NativeCallError(
            f"Gemini 音频调用失败 HTTP {r.status_code}: {r.text[:200]}", r.status_code)
    d = r.json()
    try:
        parts = d["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts) or "(无回复)"
    except Exception:
        raise RuntimeError(f"Gemini 返回格式异常: {str(d)[:200]}")
    tokens = None
    try:
        tokens = (d.get("usageMetadata") or {}).get("promptTokenCount")
    except Exception:
        tokens = None
    return text, tokens


async def _analyze_gemini_audio(profile: ModelProfile, audio_path: str,
                                 question: str, default_prompt: str) -> str:
    """Gemini 原生音频（兼容入口，只返回文本）。"""
    text, _tokens = await _gemini_audio_call(profile, audio_path, question, default_prompt)
    return text


async def analyze_audio_native(profile: ModelProfile, audio_path: str,
                                question: str, default_prompt: str,
                                duration: float = 0) -> str:
    """原生音频分析（模型真的"听"音频）。

    - Gemini 系：走原生 generateContent + inline_data（audio/*），
      因为它的 OpenAI 兼容层没有 input_audio；
    - 其它 OpenAI 兼容厂商：`input_audio` 内容段（base64 + format）。

    ⚠️ 与视频一样，只对 native 模式开放：frames 组往往是纯视觉模型，
       给它音频只会失败或行为不可预期。
    """
    if profile.mode != "native":
        raise RuntimeError(
            f"模型组「{profile.label or profile.name}」配置的是 {profile.mode} 模式，"
            f"不允许走原生音频调用（纯音频需要能听音频的 native 模型组）"
        )
    size_mb = os.path.getsize(audio_path) / (1024 * 1024)
    if size_mb > AUDIO_MAX_MB:
        raise RuntimeError(
            f"音频 {size_mb:.1f}MB 超过原生模式上限 {AUDIO_MAX_MB}MB（base64 后约 ×1.33）"
        )
    if _looks_gemini(profile):
        text, tokens = await _gemini_audio_call(profile, audio_path, question, default_prompt)
        _check_audio_tokens(tokens, duration)
        return text

    b64 = await asyncio.to_thread(_encode_media_file, audio_path)
    content = [
        {"type": "input_audio",
         "input_audio": {"data": b64, "format": audio_format(audio_path)}},
        {"type": "text", "text": default_prompt + "\n\n" + question},
    ]

    async def _call():
        async with AsyncOpenAI(api_key=profile.api_key, base_url=profile.api_base) as client:
            return await client.chat.completions.create(
                model=profile.name,
                messages=[{"role": "user", "content": content}],
                timeout=300,
                extra_headers=profile.extra_headers or None,
                extra_body=profile.extra_body or None,
            )

    resp = await _with_retry(_call)
    text = resp.choices[0].message.content or "(无回复)"
    try:
        usage = getattr(resp, "usage", None)
        _check_audio_tokens(getattr(usage, "prompt_tokens", None) if usage is not None else None,
                            duration)
    except NativeCallError:
        raise
    except Exception:
        pass
    return text


async def analyze_frames(profile: ModelProfile, grids: list[str],
                          meta: str, question: str, default_prompt: str) -> str:
    """拼图帧分析；客户端无论成功或异常都显式关闭。"""
    content = [{"type": "text", "text": meta}]
    for b in grids:
        content.append({"type": "image_url", "image_url": {"url": b, "detail": "high"}})
    tail = (default_prompt + "\n\n" + question) if default_prompt else question
    content.append({"type": "text", "text": tail})

    async def _call():
        async with AsyncOpenAI(api_key=profile.api_key, base_url=profile.api_base) as client:
            return await client.chat.completions.create(
                model=profile.name,
                messages=[{"role": "user", "content": content}],
                timeout=180,
                extra_headers=profile.extra_headers or None,
                extra_body=profile.extra_body or None,
            )

    resp = await _with_retry(_call)
    return resp.choices[0].message.content or "(无回复)"


# ══════════════════════════════════════════════════════════════
#  会话级追问（多轮对话）
# ══════════════════════════════════════════════════════════════

def _to_gemini_contents(messages: list) -> list:
    """OpenAI 风格 messages → Gemini 原生 contents（user/model；system 并入首条 user）。

    content 支持 str 或 [{type:text|image_url|video_url}]；data URI → inline_data，
    普通 URL → file_data（官方 Gemini 只认 Files API / GCS / YouTube 链接）。
    """
    contents = []
    sys_texts = []
    for m in (messages or []):
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        content = m.get("content")
        if role == "system":
            if isinstance(content, str) and content.strip():
                sys_texts.append(content.strip())
            continue
        g_role = "model" if role == "assistant" else "user"
        parts = []
        if isinstance(content, str):
            parts.append({"text": content})
        elif isinstance(content, list):
            for p in content:
                if not isinstance(p, dict):
                    continue
                pt = p.get("type")
                if pt == "text":
                    parts.append({"text": p.get("text") or ""})
                elif pt in ("image_url", "video_url"):
                    iu = p.get(pt) or {}
                    url = iu.get("url") if isinstance(iu, dict) else ""
                    default_mime = "image/jpeg" if pt == "image_url" else "video/mp4"
                    if isinstance(url, str) and url.startswith("data:"):
                        head, _, data = url.partition(",")
                        mime = head[5:].split(";")[0] or default_mime
                        parts.append({"inline_data": {"mime_type": mime, "data": data}})
                    elif isinstance(url, str) and url:
                        parts.append({"file_data": {"mime_type": default_mime,
                                                    "file_uri": url}})
        if not parts:
            parts.append({"text": ""})
        contents.append({"role": g_role, "parts": parts})
    if sys_texts:
        sys_join = "\n\n".join(sys_texts)
        for c in contents:
            if c.get("role") == "user":
                c["parts"].insert(0, {"text": sys_join})
                break
    return contents


async def _gemini_chat_call(profile: ModelProfile, messages: list) -> str:
    """官方 Gemini 端点的多轮对话（原生 generateContent；支持 inline_data 图片/视频）。"""
    import httpx
    contents = _to_gemini_contents(messages)
    payload = {"contents": contents}
    headers = {"x-goog-api-key": profile.api_key, "Content-Type": "application/json"}
    headers.update(profile.extra_headers or {})

    async def _post():
        async with httpx.AsyncClient(timeout=300) as c:
            r = await c.post(_gemini_url(profile),
                             json={**payload, **(profile.extra_body or {})},
                             headers=headers)
        _check_http_transient(r)
        return r

    r = await _with_retry(_post)
    if r.status_code != 200:
        raise NativeCallError(
            f"Gemini 对话调用失败 HTTP {r.status_code}: {r.text[:200]}", r.status_code)
    d = r.json()
    try:
        parts = d["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts) or "(无回复)"
    except Exception:
        raise RuntimeError(f"Gemini 返回格式异常: {str(d)[:200]}")


async def analyze_chat(profile: ModelProfile, messages: list) -> str:
    """多轮对话（messages 原样发；content 可以是 str 或多模态段列表）。

    追问走这里：首轮（媒体+文字）+ 首轮结论 + 之前的追问问答 + 本次问题。
    官方 Gemini 端点走原生 generateContent（OpenAI 兼容层不吃 video_url）。
    """
    if _is_official_gemini(profile):
        return await _gemini_chat_call(profile, messages)

    async def _call():
        async with AsyncOpenAI(api_key=profile.api_key, base_url=profile.api_base) as client:
            return await client.chat.completions.create(
                model=profile.name,
                messages=messages,
                timeout=180,
                extra_headers=profile.extra_headers or None,
                extra_body=profile.extra_body or None,
            )

    resp = await _with_retry(_call)
    return resp.choices[0].message.content or "(无回复)"


async def analyze_audio_chat(profile: ModelProfile, audio_path: str, messages: list) -> str:
    """多轮音频会话：messages 为 system/user/assistant 文本，音频附在最后一条 user 上。

    - Gemini 系：原生 generateContent（contents 多轮；音频 inline_data 放在最后一条 user）
    - 其它：OpenAI 兼容 chat.completions（最后一条 user 的 content 变成 input_audio + text）
    """
    if profile.mode != "native":
        raise RuntimeError(
            f"模型组「{profile.label or profile.name}」配置的是 {profile.mode} 模式，"
            f"不允许走原生音频调用（纯音频需要能听音频的 native 模型组）"
        )
    size_mb = os.path.getsize(audio_path) / (1024 * 1024)
    if size_mb > AUDIO_MAX_MB:
        raise RuntimeError(
            f"音频 {size_mb:.1f}MB 超过原生模式上限 {AUDIO_MAX_MB}MB（base64 后约 ×1.33）"
        )
    msgs = [dict(m) for m in (messages or [])]
    if not msgs:
        raise RuntimeError("空对话")
    idx = -1
    for i in range(len(msgs) - 1, -1, -1):
        if msgs[i].get("role") == "user":
            idx = i
            break
    if idx < 0:
        raise RuntimeError("对话里没有 user 消息")

    if _looks_gemini(profile):
        import httpx
        b64 = await asyncio.to_thread(_encode_media_file, audio_path)
        contents = []
        sys_text = ""
        first_user_done = False
        for i, m in enumerate(msgs):
            role = m.get("role")
            content = m.get("content")
            text = content if isinstance(content, str) else ""
            if role == "system":
                sys_text = (sys_text + "\n\n" + text).strip()
                continue
            g_role = "model" if role == "assistant" else "user"
            parts = []
            if i == idx:
                parts.append({"inline_data": {"mime_type": audio_mime(audio_path), "data": b64}})
            if not first_user_done and sys_text:
                text = sys_text + "\n\n" + text
            parts.append({"text": text})
            contents.append({"role": g_role, "parts": parts})
            first_user_done = True
        payload = {"contents": contents}
        headers = {"x-goog-api-key": profile.api_key, "Content-Type": "application/json"}
        headers.update(profile.extra_headers or {})

        async def _post():
            async with httpx.AsyncClient(timeout=300) as c:
                r = await c.post(_gemini_url(profile),
                                 json={**payload, **(profile.extra_body or {})},
                                 headers=headers)
            _check_http_transient(r)
            return r

        r = await _with_retry(_post)
        if r.status_code != 200:
            raise NativeCallError(
                f"Gemini 音频调用失败 HTTP {r.status_code}: {r.text[:200]}", r.status_code)
        d = r.json()
        try:
            parts = d["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts) or "(无回复)"
        except Exception:
            raise RuntimeError(f"Gemini 返回格式异常: {str(d)[:200]}")

    b64 = await asyncio.to_thread(_encode_media_file, audio_path)
    last = msgs[idx]
    text = last.get("content") if isinstance(last.get("content"), str) else ""
    msgs[idx] = {"role": "user", "content": [
        {"type": "input_audio",
         "input_audio": {"data": b64, "format": audio_format(audio_path)}},
        {"type": "text", "text": text},
    ]}

    async def _call():
        async with AsyncOpenAI(api_key=profile.api_key, base_url=profile.api_base) as client:
            return await client.chat.completions.create(
                model=profile.name,
                messages=msgs,
                timeout=300,
                extra_headers=profile.extra_headers or None,
                extra_body=profile.extra_body or None,
            )

    resp = await _with_retry(_call)
    return resp.choices[0].message.content or "(无回复)"
