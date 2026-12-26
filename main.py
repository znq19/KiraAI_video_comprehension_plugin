"""
Video Comprehension 插件 — QQ/B站视频理解

功能：
  - send_video 工具：下载B站视频+压缩+发送到当前聊天平台（QQ/官方/Telegram/Discord/微信/WebChat…）
  - search_bili_video 工具：搜索B站视频
  - analyze_video 工具（默认关）：视频内容分析
  - 自动链接检测钩子（默认关）
  - 缓存双向：B站 → files/video_cache/，其他 → files/video_analysis_cache/
"""
from __future__ import annotations

# ── 导入区 ──

import asyncio
import base64
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import Optional

_PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))

from core.plugin import BasePlugin, logger, on, Priority, register
from core.chat.message_utils import KiraMessageEvent, KiraMessageBatchEvent
from core.chat import MessageChain
from core.chat.message_elements import Text, Video
from core.provider import LLMRequest
from core.prompt_manager import Prompt
from core.utils.path_utils import get_data_path

try:  # 包方式加载（框架 plugins.<dir>.main）：相对导入，不污染顶层模块名
    from .process_utils import stop_process
    from .video_processor import (process_video, compress_video, clip_video, download_video,
                                  extract_audio, detect_speech_ranges, merge_ranges, slice_audio,
                                  slice_audio_precise,
                                  get_video_info_async, probe_audio, compress_audio, clip_audio,
                                  concat_audio, normalize_segments)
    from .asr import (transcribe as asr_transcribe, build_timeline_doc, ASRError,
                      normalize_segments_by_duration)
    from .video_host import upload_to_any, UploadError, DEFAULT_HOSTS as DEFAULT_UPLOAD_HOSTS
    from .llm_proxy import (ModelProfile, select_model, build_meta, build_audio_meta,
                            analyze_frames, analyze_native, analyze_audio_native,
                            analyze_chat, analyze_audio_chat, _is_official_gemini,
                            AUDIO_MAX_MB, _as_dict)
    from .bili_dl import (search_bili, get_bili_info, get_ai_summary, download_bili_video,
                          extract_bvid, get_bilibili_subtitle, get_bili_direct_url,
                          download_bili_audio)
    from .sent_ledger import SentLedger
except ImportError:  # 独立运行 / 测试直接 import main 时回退顶层模块
    if _PLUGIN_DIR not in sys.path:
        sys.path.insert(0, _PLUGIN_DIR)
    from process_utils import stop_process
    from video_processor import (process_video, compress_video, clip_video, download_video,
                                 extract_audio, detect_speech_ranges, merge_ranges, slice_audio,
                                 slice_audio_precise,
                                 get_video_info_async, probe_audio, compress_audio, clip_audio,
                                 concat_audio, normalize_segments)
    from asr import (transcribe as asr_transcribe, build_timeline_doc, ASRError,
                     normalize_segments_by_duration)
    from video_host import upload_to_any, UploadError, DEFAULT_HOSTS as DEFAULT_UPLOAD_HOSTS
    from llm_proxy import (ModelProfile, select_model, build_meta, build_audio_meta,
                           analyze_frames, analyze_native, analyze_audio_native,
                           analyze_chat, analyze_audio_chat, _is_official_gemini,
                           AUDIO_MAX_MB, _as_dict)
    from bili_dl import (search_bili, get_bili_info, get_ai_summary, download_bili_video,
                         extract_bvid, get_bilibili_subtitle, get_bili_direct_url,
                         download_bili_audio)
    from sent_ledger import SentLedger

# B站「锦上添花」查询（标题 / 时长提示）的超时：慢网下不能拖住整个分析流程
BILI_INFO_QUICK_TIMEOUT = 8.0

BILI_RE = re.compile(r"(BV[0-9A-Za-z]{10}|b23\.tv/[^\s]+|bilibili\.com/(?:video/|BV))", re.I)


# ── ffmpeg 静态包解压（同步函数，仅供 asyncio.to_thread 调用） ─────────────
# 解压 100MB+ 的 zip/tar 是 CPU+磁盘密集操作；放在事件循环里会整段卡住消息收发
# 与 WS 心跳。抽成同步函数后用 to_thread 执行，行为与原实现逐步一致。

def _extract_static_ffmpeg_windows(blob: bytes, static_dir: str) -> bool:
    """只写出 ffmpeg.exe/ffprobe.exe，两个都存在才成功；不释放包内目录。"""
    import io
    import zipfile

    got = set()
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        for name in zf.namelist():
            base = name.replace("\\", "/").rsplit("/", 1)[-1]
            if base not in ("ffmpeg.exe", "ffprobe.exe"):
                continue
            with zf.open(name) as src, open(os.path.join(static_dir, base), "wb") as dst:
                shutil.copyfileobj(src, dst)
            got.add(base)
    return got == {"ffmpeg.exe", "ffprobe.exe"}


def _extract_static_ffmpeg_linux(blob: bytes, static_dir: str) -> bool:
    """只写出 ffmpeg/ffprobe，两个都存在才成功；不释放包内目录。"""
    import io
    import tarfile

    got = set()
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        for m in tar.getmembers():
            base = m.name.replace("\\", "/").rsplit("/", 1)[-1]
            if base not in ("ffmpeg", "ffprobe") or not m.isfile():
                continue
            src = tar.extractfile(m)
            if src is None:
                continue
            with src, open(os.path.join(static_dir, base), "wb") as dst:
                shutil.copyfileobj(src, dst)
            os.chmod(os.path.join(static_dir, base), 0o755)
            got.add(base)
    return got == {"ffmpeg", "ffprobe"}


#: 文本收集上限：只用于找链接/匹配原消息，绝不能把 base64 媒体整段拼进来
_MAX_VALUE_LEN = 4096
_MAX_TOTAL_LEN = 65536
_CHAIN_TEXT_KEYS = ("text", "data", "json", "raw", "url", "content", "summary",
                    "qqdocurl", "prompt", "desc", "title", "caption")


def _short_json(value, limit: int = _MAX_VALUE_LEN) -> str:
    """把 dict/list 序列化为 JSON；含超长字符串（base64 等）或总长超限就放弃。"""
    try:
        if isinstance(value, dict):
            if len(value) > 64:
                return ""
            items = value.items()
        elif isinstance(value, (list, tuple)):
            if len(value) > 64:
                return ""
            items = ((None, v) for v in value)
        else:
            return ""
        for key, val in items:
            if isinstance(key, str) and len(key) > 256:
                return ""
            if isinstance(val, str):
                if len(val) > limit:
                    return ""
            elif isinstance(val, (dict, list, tuple)):
                if not _short_json(val, limit):
                    return ""
        text = json.dumps(value, ensure_ascii=False)
        return text if len(text) <= limit else ""
    except Exception:
        return ""


def _collect_chain_text(chain) -> str:
    """收集消息链里所有可能带链接的文本（有长度上限，跳过 base64 大字段）。

    ⚠️ 不能只看 Text 元素：QQ 小程序卡片（app=com.tencent.miniapp_01）之类的
    元素不是 Text 类型，但它们的字段里带着 qqdocurl（B站短链）。
    只取短字段，避免每条图片/贴纸消息都把整段 base64 拼进来再跑正则。
    """
    parts: list = []
    total = 0

    def _add(v) -> bool:
        nonlocal total
        if not isinstance(v, str) or not v:
            return True
        if len(v) > _MAX_VALUE_LEN:
            return True
        parts.append(v)
        total += len(v) + 1
        return total < _MAX_TOTAL_LEN

    try:
        items = list(chain or [])
    except Exception:
        return ""
    for ele in items:
        try:
            if isinstance(ele, Text):
                if not _add(getattr(ele, "text", "") or ""):
                    break
                continue
            for key in _CHAIN_TEXT_KEYS:
                v = getattr(ele, key, None)
                if v is None:
                    continue
                if isinstance(v, str):
                    if not _add(v):
                        return "\n".join(parts)
                elif isinstance(v, (dict, list, tuple)):
                    if not _add(_short_json(v)):
                        return "\n".join(parts)
        except Exception:
            continue
    return "\n".join(parts)


def _find_link_in_obj(obj, depth: int = 0):
    """在 raw_message 结构里找 B站链接（只扫短字符串，避免整包 json.dumps）。"""
    if depth > 4:
        return "", ""
    if isinstance(obj, str):
        if len(obj) > _MAX_VALUE_LEN:
            return "", ""
        m = BILI_RE.search(obj)
        if not m:
            return "", ""
        val = m.group(0)
        mb = BVID_RE.search(val)
        if mb:
            return mb.group(0), ""
        if "b23.tv/" in val:
            return "", val if val.startswith("http") else "https://" + val
        return "", ""
    if isinstance(obj, dict):
        for v in obj.values():
            bvid, url = _find_link_in_obj(v, depth + 1)
            if bvid or url:
                return bvid, url
        return "", ""
    if isinstance(obj, (list, tuple)):
        for v in obj:
            bvid, url = _find_link_in_obj(v, depth + 1)
            if bvid or url:
                return bvid, url
    return "", ""


BVID_RE = re.compile(r"BV[0-9A-Za-z]{10}")

# 时间段分析限制
MAX_SEGMENTS = 5          # 一次最多几段
MAX_SEGMENT_SEC = 300     # 单段最长秒数


class VideoAnalysisError(Exception):
    """可展示给用户的分析失败；由任务系统标记为 failed，而非假完成。"""


class VideoSession:
    __slots__ = (
        "session_id", "sid", "source", "source_url", "title",
        "compressed_path", "duration", "width", "height",
        "grids_base64", "scene_count", "total_frames", "timestamps",
        "file_size_mb", "compressed_size_mb",
        "analysis", "analysis_model", "analysis_mode",
        "history", "last_interact", "bili_ai_summary",
        "host_url", "transcript_doc", "model_tag",
        "bvid", "cid", "transcript_ref",
        "first_question", "doc_context", "first_media_kind", "first_media_mode",
    )
    def __init__(self, session_id, sid, source, source_url):
        self.session_id = session_id
        self.sid = sid
        self.source = source
        self.source_url = source_url
        self.title = ""
        self.compressed_path = ""
        self.duration = 0.0
        self.width = self.height = 0
        self.grids_base64 = []
        self.scene_count = 0
        self.total_frames = 0
        self.timestamps = []
        self.file_size_mb = self.compressed_size_mb = 0.0
        self.analysis = ""
        self.analysis_model = ""
        self.analysis_mode = ""
        self.history = []
        self.last_interact = time.time()
        self.bili_ai_summary = None
        self.host_url = ""          # 上传到文件中转后的公开直链（若有）
        self.transcript_doc = ""    # 语音转写时间轴文档（若有）
        self.model_tag = ""         # 该会话首次分析用的模型组（追问默认沿用，避免"换模型"）
        self.bvid = ""              # B站来源的 BV 号（懒抽帧重建 / 转写复用）
        self.cid = 0                # B站 cid
        self.transcript_ref = ""    # 首次转写用的文件路径（时间段分析复用，避免重复 ASR）
        self.first_question = ""    # 首轮问题（会话级追问的对话第 1 轮）
        self.doc_context = ""       # 额外资料文本（音频元信息；视频一般留空）
        self.first_media_kind = ""  # 首轮给模型的媒体：native(视频) / frames(拼图) / audio / none
        self.first_media_mode = ""  # 首轮实际传输方式：base64 / direct(B站直链) / upload(上传链接) / frames / audio

    def is_stale(self, ttl: int) -> bool:
        return time.time() - self.last_interact > ttl * 60

    def add_turn(self, q: str, a: str):
        self.history.append({"role": "user", "text": q})
        self.history.append({"role": "bot", "text": a})
        # 当前追问路径不读取 history，不能把它的语义偷偷接进模型输入；
        # 只限制内存占用，保留最近 40 轮问答，现有回答行为完全不变。
        if len(self.history) > 80:
            del self.history[:-80]
        self.last_interact = time.time()


class VideoTask:
    """一次后台分析任务的显式记录。

    设计要点（对应「与框架工具超时脱钩」）：
      - 工具调用只负责建任务并立刻返回（L1：提交路径永不 await 分析体）
      - 真正的分析体跑在独立 Task 上，且内部重活全部离开事件循环（L2）
      - 即使工具协程被框架 wait_for 取消，任务依然存活并最终通告（L3）
    """
    __slots__ = ("task_id", "sid", "kind", "state", "created_at", "started_at",
                 "finished_at", "session_id", "title", "detail", "result", "error",
                 "progress", "asyncio_task", "cancel_requested", "budget_exceeded",
                 "notified", "slot_released", "queue_timer", "_dup_key", "reserved",
                 "media_kind")

    def __init__(self, task_id: str, sid: str, kind: str, title: str = "", detail: str = "",
                 dup_key: str = "", media_kind: str = "video"):
        self.task_id = task_id
        self.sid = sid
        self.kind = kind                  # first | segment | followup
        self.media_kind = media_kind      # video | audio（只影响文案与提示，不影响调度）
        self.state = "queued"             # queued | running | done | failed | rejected | cancelled
        self.created_at = time.time()
        self.started_at = 0.0
        self.finished_at = 0.0
        self.session_id = ""
        self.title = title
        self.detail = detail              # 头部展示用的一行（时长/画质等）
        self.result = ""                  # 完整结果文本（通告用）
        self.error = ""
        self.progress = "已排队"
        self.asyncio_task: Optional[asyncio.Task] = None
        self.cancel_requested = False
        self.budget_exceeded = False
        self.notified = False
        self.slot_released = False
        self.queue_timer: Optional[asyncio.Task] = None
        self._dup_key = dup_key           # 去重键（防 bot 重复调用导致重复下载）
        self.reserved = False             # 是否已占住并发槽（提交时同步决定）

    @property
    def elapsed(self) -> float:
        end = self.finished_at or time.time()
        return max(0.0, end - (self.started_at or self.created_at))


class VideoComprehensionPlugin(BasePlugin):
    def __init__(self, ctx, cfg: dict):
        super().__init__(ctx, cfg)
        # 运行状态（改配置会重建实例：框架 update_plugin_config → terminate + 新实例）
        self._pending: dict[str, dict] = {}
        self._sessions: dict[str, VideoSession] = {}
        self._sid_sessions: dict[str, list[str]] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._cleanup: Optional[asyncio.Task] = None
        self._auto_sent: dict[str, list] = {}  # sid → [{rid,state,bvid,title,file_path,match_keys,message_id,ts,...}]
        self._recent_auto: dict[str, dict] = {}  # sid → {BV号: (发送时间, 标题)}，防重发窗口
        self._ffmpeg_ok = False
        self._ffmpeg_task: Optional[asyncio.Task] = None
        self._stream_unsupported = False
        self._upload_cache: dict[str, str] = {}   # 本地路径 → 已上传的公开 URL
        self._cached_videos: dict[str, list] = {}   # sid → [{orig_name, path, rel, size_mb, ts}, ...]
        self._cached_audios: dict[str, list] = {}   # sid → 同上（纯音频：QQ 语音/音乐文件）
        self._video_failures: dict[str, dict] = {}  # sid → {原文件名: 失败原因}（供消息改写）
        self._video_failure_times: dict[str, float] = {}  # sid → 最近失败时间（30 分钟后清理）
        self._asr_tasks: dict[str, asyncio.Task] = {}   # 转写缓存 key → 进行中的任务
        # ── 异步分析任务（v1.17.0） ──
        self._tasks: dict[str, VideoTask] = {}          # 内部 UUID → VideoTask（显示短号可跨会话重复）
        self._task_seq: dict[str, int] = {}             # sid → 已发放的短号计数
        self._chat_running: dict[str, int] = {}         # sid → 正在跑的分析任务数
        self._global_running = 0
        self._slot_events: dict[str, asyncio.Event] = {}  # sid → 槽位释放唤醒
        self._notice_buffer: dict[str, list] = {}       # sid → [已完成待合并通告的任务]
        self._flushing: set = set()                     # 正在发通告的会话（防竞态）
        self._notice_tasks: set = set()
        self._notice_retries: dict[str, int] = {}       # sid → 已连续发布失败次数
        self._background_tasks: set = set()             # 后台任务引用（防被 GC 回收）
        self._migrated_keys: set = set()
        self._bg_sem: Optional[asyncio.Semaphore] = None   # 缓存/转写用的后台闸
        self._bg_sem_limit = 0                             # 上面那个闸的上限（配置变了要重建）
        self._ledger = None
        self._ledger_save_task: Optional[asyncio.Task] = None
        self._notice_fail_since: dict = {}
        self._load_cfg(cfg)

    @staticmethod
    def _safe_dir(raw, default: str) -> Path:
        """缓存目录必须落在 data/ 内（防止绝对路径 / `..` 让清理删到别处）。"""
        base = Path(get_data_path()).resolve()
        try:
            cand = Path(str(raw or default))
            cand = (cand if cand.is_absolute() else base / cand).resolve()
            if cand == base or base in cand.parents:
                return cand
        except Exception:
            pass
        logger.warning("[VC] 缓存目录越出 data/，已回落默认 %s: %s", default, raw)
        return base / default

    def _load_cfg(self, cfg: dict):
        """读取/热重载配置（不影响会话与后台任务状态）"""
        # 配置自动迁移：必须在读取之前，保证本次运行就用上新默认值
        try:
            self._migrate_config(cfg)
        except Exception as e:
            logger.warning("[VC] 配置迁移异常（已忽略，不影响加载）: %s", e)
        basic = cfg.get("section_basic", {}) or {}
        self.enabled = basic.get("enabled", True)
        self.video_analysis_enabled = basic.get("video_analysis_enabled", False)
        self.default_model = str(basic.get("default_model", "auto"))
        self.allowed_adapters = basic.get("allowed_adapters", [])
        self.max_session_per_user = int(basic.get("max_session_per_user", 5))
        self.auto_cache_video = bool(basic.get("auto_cache_video", True))
        # native 模式懒抽帧：首次分析不抽帧（降级/追问时按需补，省 7~19s）
        self.native_lazy_frames = bool(basic.get("native_lazy_frames", True))

        # 双缓存
        cs = cfg.get("section_cache", {}) or {}
        self.bili_cache_dir = str(self._safe_dir(cs.get("bili_cache_dir", "files/video_cache"), "files/video_cache"))
        self.bili_max_cache = int(cs.get("bili_max_cache_files", 100))
        self.bili_cleanup = int(cs.get("bili_cleanup_count", 20))
        self.other_cache_dir = str(self._safe_dir(cs.get("other_cache_dir", "files/video_analysis_cache"), "files/video_analysis_cache"))
        self.other_max_cache = int(cs.get("other_max_cache_files", 200))
        self.other_cleanup = int(cs.get("other_cleanup_count", 30))
        self.cache_max_file_mb = int(cs.get("cache_max_file_mb", 20))
        self.cache_ttl_hours = float(cs.get("cache_ttl_hours", 24))
        self.cache_max_total_mb = int(cs.get("cache_max_total_mb", 2048))

        self._profiles: list[ModelProfile] = []
        for g in range(1, 5):
            p = ModelProfile.from_cfg(cfg, g)
            if p: self._profiles.append(p)

        fs = cfg.get("section_frame", {}) or {}
        self.target_frames = int(fs.get("target_frames", 40))
        self.max_per_grid = int(fs.get("max_frames_per_grid", 20))
        self.grid_cols = int(fs.get("grid_cols", 5))
        self.scene_threshold = float(fs.get("scene_threshold", 0.3))
        self.cell_width = int(fs.get("frame_width", 320))
        self.cell_ratio = fs.get("frame_ratio", "16:9")
        # 真·场景变化检测（ffmpeg scene score；关掉则只剩 I 帧+均匀）
        self.scene_detect = bool(fs.get("scene_detect", True))
        # 抽帧前是否先压 720p（默认关：拼图单元只有 320px 宽，压缩零收益还降画质）
        self.compress_before_frames = bool(fs.get("compress_before_frames", False))

        lm = cfg.get("section_limits", {}) or {}
        self.max_file_mb = int(lm.get("max_file_size_mb", 200))
        _md = int(lm.get("max_duration_sec", 0) or 0)
        if _md <= 0:
            # 0 = 自动跟随：取所有已启用模型组里最大的时长上限。
            # 避免"组里配了 1800 秒，却被这里 600 秒的硬上限先拦死"的矛盾。
            _md = max([p.max_video_sec for p in self._profiles] or [600])
        self.max_duration = _md
        self.max_duration_auto = int(lm.get("max_duration_sec", 0) or 0) <= 0
        self.dl_timeout = int(lm.get("download_timeout_sec", 120))

        bs = cfg.get("section_bili", {}) or {}
        self.bili_enabled = bs.get("bili_enabled", True)
        self.bili_cookie = bs.get("bili_cookie", "")
        self.bili_use_ai = bs.get("bili_use_ai_summary", False)
        self.bili_search_n = int(bs.get("bili_search_count", 5))
        self.bili_max_dl = int(bs.get("bili_max_download_sec", 1800))
        self.auto_install_ffmpeg = bool(basic.get("auto_install_ffmpeg", True))
        self.auto_send_link = bs.get("auto_send_link", False)
        # 诊断用：只检测不发送（用于定位"收到链接就崩"是检测阶段还是发送阶段）
        self.auto_send_dry_run = bool(bs.get("auto_send_dry_run", False))
        # 防重发窗口：默认关闭（交给模型按上下文自行判断）；开启后 pending 期间
        # 拦 send_video，成功后 window 秒内拦同一个 BV。
        self.send_dedup_enabled = bool(bs.get("send_dedup_enabled", False))
        try:
            self.send_dedup_window_sec = int(bs.get("send_dedup_window_sec", 20))
        except (TypeError, ValueError):
            self.send_dedup_window_sec = 20
        self.send_dedup_window_sec = max(5, min(600, self.send_dedup_window_sec))
        # NapCat 的 upload_file_stream（第三方扩展 action，分块上传）—— 默认关闭。
        # 官方 NapCat 没有它，同类软件（AstrBot 等）也不用它；直接用本地路径发送
        # 对 NapCat / SnowLuma 都够用。开启后才尝试分块上传（失败仍会自动降级）。
        self.napcat_stream = bool(bs.get("napcat_stream_upload", False))
        self.auto_send_allowed_sid = [str(s).strip() for s in bs.get("auto_send_allowed_sid", []) if str(s).strip()]
        self.search_show_desc = bs.get("search_show_desc", True)
        self.search_desc_max_chars = int(bs.get("search_desc_max_chars", 100))
        self.bili_download_quality = bs.get("bili_download_quality", "low")
        self.bili_compress_quality = bs.get("bili_compress_quality", "original")
        # Range 分片并发下载（1=关闭；实测 12 片：15MB 16s → 1.8s）
        try:
            self.bili_download_parallel_parts = max(1, min(32, int(bs.get("bili_download_parallel_parts", 12) or 1)))
        except (TypeError, ValueError):
            self.bili_download_parallel_parts = 12

        ss = cfg.get("section_session", {}) or {}
        self.session_ttl = int(ss.get("session_ttl_minutes", 30))
        self.send_video_quality = ss.get("send_video_quality", "low")
        self.default_prompt = ss.get("default_prompt",
            "你刚刚收到一个视频。请分析其内容，包括：\n1. 视频整体描述\n2. 关键事件时间线\n3. 值得注意的细节\n4. 语音/对话内容")
        # 纯音频（QQ 语音/音乐文件）的默认提示词：与视频分开，避免让模型「描述画面」
        self.audio_default_prompt = ss.get("audio_default_prompt",
            "你刚刚收到一段音频。请分析其内容，包括：\n1. 这是什么（人声/音乐/环境音/混合）\n2. 主要内容或歌词/对话\n3. 情绪与风格\n4. 值得注意的细节（时间点）")
        self.audio_enabled_basic = basic.get("audio_analysis_enabled", True)
        # 音频上限默认跟随视频上限（音乐文件通常比视频小，不必单独配）
        self.max_audio_mb = int(lm.get("max_audio_size_mb", 0) or 0) or self.max_file_mb
        self.max_audio_duration = max(1, int(lm.get("max_audio_duration_sec", 0) or 0)
                                      or self.max_duration)

        us = cfg.get("section_upload", {}) or {}
        self.upload_enabled = bool(us.get("upload_enabled", True))
        # 多源：upload_hosts（list）优先；兼容配置里遗留的 upload_host（string）
        #   ⚠️ 兼容读取要保留（老用户配置里可能只有 upload_host），
        #      但不必再存一份 self.upload_host —— 那是改造前的死代码。
        hosts = us.get("upload_hosts")
        if hosts is None:
            old = us.get("upload_host")
            hosts = [old] if old else []
        if isinstance(hosts, str):
            hosts = [hosts]
        self.upload_hosts = [str(h).strip() for h in (hosts or []) if str(h).strip()] \
            or list(DEFAULT_UPLOAD_HOSTS)

        # ── 语音转写（给模型补上"声音"信息） ──
        au = cfg.get("section_audio", {}) or {}
        self.audio_enabled = bool(au.get("audio_transcribe_enabled", True))
        self.audio_base_url = str(au.get("audio_stt_base_url", "") or "").strip()
        self.audio_api_key = str(au.get("audio_stt_api_key", "") or "").strip()
        self.audio_model = str(au.get("audio_stt_model", "") or "").strip()
        self.audio_wait_sec = float(au.get("audio_wait_sec", 60) or 60)
        self.audio_max_sec = float(au.get("audio_max_sec", 0) or 0)
        self.audio_language = str(au.get("audio_language", "") or "").strip()
        self.audio_timeout = float(au.get("audio_timeout_sec", 300) or 300)
        self.audio_use_proxy = bool(au.get("audio_use_proxy", False))
        self.audio_block_sec = float(au.get("audio_block_sec", 30) or 30)
        self.audio_gap_sec = float(au.get("audio_gap_sec", 2.5) or 2.5)
        self.bili_use_subtitle = bool(au.get("bili_use_subtitle", True))
        self.bili_direct_url = bool(bs.get("bili_direct_url", True))
        self.audio_extra_headers = _as_dict(au.get("audio_stt_extra_headers"))
        self.audio_extra_body = _as_dict(au.get("audio_stt_extra_body"))
        self.cache_scope = str(cs.get("cache_scope", "mentioned") or "mentioned").strip().lower()
        if self.cache_scope not in ("mentioned", "batch", "all"):
            self.cache_scope = "mentioned"
        self.audio_max_blocks = int(au.get("audio_max_blocks", 80) or 80)
        self.audio_concurrency = max(1, min(32, int(au.get("audio_concurrency", 10) or 10)))
        self.audio_silence_db = float(au.get("audio_silence_db", -35) or -35)
        # 长音频分段并发转写（默认开；audio_chunk_sec=0 关闭）
        self.audio_chunk_parallel = bool(au.get("audio_chunk_parallel", True))
        try:
            self.audio_chunk_sec = max(0, int(au.get("audio_chunk_sec", 60) or 0))
        except (TypeError, ValueError):
            self.audio_chunk_sec = 60
        self.upload_max_mb = int(us.get("upload_max_mb", 200))
        # 内联 / 压缩阈值 MB：≤该值直接 base64（最快、不压缩）；>该值先压 720p 到 ≤该值。
        # （旧的 upload_compress_over_mb 已合并进这一项，不再读取——旧配置里的残留键会被忽略）
        try:
            self.native_base64_max_mb = max(1, int(us.get("native_base64_max_mb", 20) or 20))
        except (TypeError, ValueError):
            self.native_base64_max_mb = 20
        for _p in self._profiles:          # 把内联上限回填给模型组（llm_proxy 用）
            try:
                _p.max_inline_mb = float(self.native_base64_max_mb)
            except Exception:
                pass
        self.upload_timeout = int(us.get("upload_timeout_sec", 300))
        self.upload_keep_name = bool(us.get("upload_keep_name", True))
        self.upload_use_proxy = bool(us.get("upload_use_proxy", False))

        # ── 异步与并发（v1.17.0） ──
        ac = cfg.get("section_async", {}) or {}
        self.async_analyze = bool(ac.get("async_analyze", True))
        self.async_followup = bool(ac.get("async_followup", False))
        self.max_parallel_per_chat = max(1, min(10, int(ac.get("max_parallel_per_chat", 3) or 3)))
        self.max_parallel_global = max(0, min(32, int(ac.get("max_parallel_global", 6) or 0)))
        self.queue_timeout_sec = max(0, int(ac.get("queue_timeout_sec", 600) or 0))
        self.analysis_budget_sec = max(1, int(ac.get("analysis_budget_sec", 200) or 200))
        self.pipeline_hard_timeout_sec = max(0, int(ac.get("pipeline_hard_timeout_sec", 0) or 0))
        try:
            self.notice_coalesce_sec = max(0.0, float(ac.get("notice_coalesce_sec", 0.0) or 0))
        except (TypeError, ValueError):
            self.notice_coalesce_sec = 0.0
        self.task_keep_minutes = max(1, int(ac.get("task_keep_minutes", 30) or 30))

    # ── 配置自动迁移（只做一次，原子安全） ──

    # (标记名, section, key, 旧默认值, 新默认值)
    _CONFIG_MIGRATIONS = (
        ("bili_max_download_sec_600_to_1800", "section_bili", "bili_max_download_sec", 600, 1800),
        ("audio_concurrency_5_to_10", "section_audio", "audio_concurrency", 5, 10),
        ("notice_coalesce_sec_2_to_0", "section_async", "notice_coalesce_sec", 2.0, 0.0),
    )

    def _migration_marker_path(self) -> str:
        """迁移标记写在**插件自己的数据目录**，不碰框架的配置文件结构。"""
        try:
            base = Path(self.ctx.get_plugin_data_dir())
        except Exception as e:
            logger.warning("[VC] 无法定位插件数据目录，跳过配置迁移: %s", e)
            return ""
        return str(base / "config_migrations.json")

    def _migrate_config(self, cfg: dict) -> None:
        """把「用户从未改过的」旧默认值升级到新默认值。

        为什么不能靠「当前值 == 旧默认」判断：框架在启动时会把 schema 里所有
        缺失的 key 补成默认值（plugin_registry._ensure_plugin_config），
        所以配置文件里一定有这两个 key —— 光看值分不清「用户改的 600」和
        「一直是默认的 600」。因此必须带标记，且**先写标记、后应用**：
        万一写标记失败，宁可这次不迁移，也绝不会二次覆盖用户的手动修改。
        """
        marker_path = self._migration_marker_path()
        if not marker_path:
            return

        # 1) 读标记（损坏 → 视为空，并告警）
        marks: dict = {}
        try:
            if os.path.isfile(marker_path):
                with open(marker_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    marks = loaded
        except Exception as e:
            logger.warning("[VC] 配置迁移标记读取失败（将按未迁移处理）: %s", e)

        # 2) 挑出「未标记」且「当前值 == 旧默认」的迁移项
        pending = []
        for name, section, key, old_default, new_default in self._CONFIG_MIGRATIONS:
            if marks.get(name):
                self._migrated_keys.add(f"{section}.{key}")
                continue
            sec = cfg.get(section)
            if not isinstance(sec, dict) or key not in sec:
                continue                       # 用户配置里没这一项 → 无需迁移
            try:
                cur = float(sec.get(key))
            except (TypeError, ValueError):
                continue
            if cur == float(old_default):
                pending.append((name, section, key, old_default, new_default))

        if not pending:
            return

        # 3) 先写标记（原子）—— 顺序不能反
        try:
            for name, section, key, old_default, new_default in pending:
                marks[name] = {"at": int(time.time()), key: new_default}
            self._atomic_write_json(marker_path, marks)
        except Exception as e:
            logger.warning("[VC] 配置迁移标记写入失败，本次不迁移（下次启动再试）: %s", e)
            return

        # 4) 再改内存配置
        applied = []
        for name, section, key, old_default, new_default in pending:
            cfg.setdefault(section, {})[key] = new_default
            self._migrated_keys.add(f"{section}.{key}")
            applied.append(f"{key} {old_default} → {new_default}")

        # 5) 原子写回插件配置（保留其它字段；失败只告警，不影响插件加载）
        try:
            self._persist_plugin_cfg(cfg, [(sec, key) for _n, sec, key, _o, _new in pending])
            logger.info("[VC] 配置迁移完成（仅迁移未修改过的项）：%s；已标记，不会重复迁移",
                        "，".join(applied))
        except Exception as e:
            logger.warning("[VC] 配置迁移已生效但写回失败（本次运行仍用新值）: %s", e)

    @staticmethod
    def _atomic_write_json(path: str, data: dict) -> None:
        """tmp + os.replace 原子写，避免写一半把配置搞坏。"""
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        tmp = f"{path}.tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    def _persist_plugin_cfg(self, cfg: dict, only_keys=None) -> None:
        """把插件配置写回 data/config/plugins/{plugin_id}.json（原子）。

        只写 `only_keys` 指定的键（迁移只改这些），以盘上内容为基底合并：
        用户手改的其它字段、以及迁移期间并行更新都不会被覆盖。
        """
        path = self._plugin_cfg_path()
        if not path:
            return
        on_disk: dict = {}
        try:
            if os.path.isfile(path):
                with open(path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    on_disk = loaded
        except Exception as e:
            logger.warning("[VC] 读取插件配置失败，跳过写回: %s", e)
            return

        merged = dict(on_disk)
        if only_keys:
            for section, key in only_keys:
                sec_cfg = cfg.get(section) if isinstance(cfg.get(section), dict) else {}
                if key not in sec_cfg:
                    continue
                if isinstance(merged.get(section), dict):
                    merged[section] = {**merged[section], key: sec_cfg[key]}
                else:
                    merged[section] = {key: sec_cfg[key]}
        else:
            for section, values in cfg.items():
                if isinstance(values, dict) and isinstance(merged.get(section), dict):
                    merged[section] = {**merged[section], **values}
                else:
                    merged[section] = values
        self._atomic_write_json(path, merged)

    def _plugin_data_dir(self):
        try:
            d = self.ctx.get_plugin_data_dir()
            if d:
                return Path(d)
        except Exception:
            pass
        try:
            return Path(get_data_path()) / "plugin_data" / "video-comprehension"
        except Exception:
            return None

    def _record_sent(self, sid, mid, **fields):
        """记录已发送视频（用户引用时给主 LLM 补说明）。"""
        led = self._ledger
        if led is None:
            return
        try:
            led.record(sid, mid, **fields)
            self._schedule_ledger_save()
        except Exception:
            logger.exception("[VC] 记录已发送台账失败（忽略）")

    def _schedule_ledger_save(self):
        task = self._ledger_save_task
        if task is not None and not task.done():
            return
        try:
            self._ledger_save_task = asyncio.create_task(self._save_ledger_later())
        except Exception:
            pass

    async def _save_ledger_later(self):
        try:
            await asyncio.sleep(2.0)
            led = self._ledger
            if led is not None:
                await asyncio.to_thread(led.save_sync)
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.warning("[VC] 台账后台写盘失败（忽略）")

    def _plugin_cfg_path(self) -> str:
        """定位框架的插件配置文件 data/config/plugins/{plugin_id}.json"""
        try:
            base = Path(get_data_path()) / "config" / "plugins"
        except Exception:
            return ""
        pid = ""
        try:
            import json as _json
            mf = os.path.join(_PLUGIN_DIR, "manifest.json")
            if os.path.isfile(mf):
                with open(mf, "r", encoding="utf-8") as f:
                    pid = str((_json.load(f) or {}).get("plugin_id") or "")
        except Exception:
            pid = ""
        if not pid:
            pid = os.path.basename(_PLUGIN_DIR)
        return str(base / f"{pid}.json")


    @staticmethod
    def _append_path(directory: str) -> None:
        """PATH 追加（不前置）：不遮蔽系统已有命令。"""
        cur = os.environ.get("PATH", "")
        parts = cur.split(os.pathsep) if cur else []
        if directory not in parts:
            os.environ["PATH"] = (cur + os.pathsep + directory) if cur else directory

    @staticmethod
    async def _ffmpeg_binaries_work(ffmpeg_bin: str, ffprobe_bin: str) -> bool:
        """下载/解压出的静态二进制必须能执行（-version），否则视为失败。"""
        for binary in (ffmpeg_bin, ffprobe_bin):
            try:
                proc = await asyncio.create_subprocess_exec(
                    binary, "-version",
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                rc = await asyncio.wait_for(proc.wait(), timeout=10)
                if rc != 0:
                    return False
            except Exception:
                return False
        return True

    async def _ensure_ffmpeg_async(self):
        """后台异步确保 ffmpeg 可用

        策略：shutil.which() 检查 PATH → 有就用
              → 没有就下载静态 ffmpeg 到缓存目录
              → 加到 os.environ['PATH'] 全局生效
        """
        if self._ffmpeg_ok:
            return True

        # 1) 检查 PATH（ffmpeg + ffprobe 都需要）
        ffmpeg_path = shutil.which("ffmpeg")
        ffprobe_path = shutil.which("ffprobe")
        if ffmpeg_path and ffprobe_path:
            self._ffmpeg_ok = True
            logger.info("[VC] ✅ ffmpeg+ffprobe 已可用: %s / %s", ffmpeg_path, ffprobe_path)
            return True
        if ffmpeg_path and not ffprobe_path:
            logger.warning("[VC] ffmpeg 存在但 ffprobe 缺失，将继续安装/补齐")
        if not self.auto_install_ffmpeg:
            logger.warning("[VC] ❌ ffmpeg 不可用，且已关闭自动安装（设置 → 允许自动安装 ffmpeg）")
            return False

        import platform as _pf
        system = _pf.system().lower()
        logger.info("[VC] ffmpeg 不在 PATH 中，系统=%s，准备下载静态版本...", system)

        # 2) 尝试系统包管理器（仅 Linux）
        if system == "linux":
            for pm, cmd in [("apk", ["apk", "add", "ffmpeg"]),
                            ("apt-get", ["apt-get", "install", "-y", "ffmpeg"])]:
                try:
                    which_pm = shutil.which(pm)
                    if not which_pm:
                        continue
                    proc = await asyncio.create_subprocess_exec(
                        *cmd, stdout=asyncio.subprocess.DEVNULL,
                        stderr=asyncio.subprocess.DEVNULL,
                    )
                    try:
                        rc = await proc.wait()
                    except asyncio.CancelledError:
                        await asyncio.shield(stop_process(proc))
                        raise
                    if rc == 0 and shutil.which("ffmpeg") and shutil.which("ffprobe"):
                        self._ffmpeg_ok = True
                        logger.info("[VC] ✅ ffmpeg+ffprobe 通过 %s 安装成功", pm)
                        return True
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    logger.debug("[VC] %s 安装 ffmpeg 失败，尝试下一方式: %s", pm, e)

        # 3) 下载静态 ffmpeg（Win/Linux 通用兜底）
        static_dir = os.path.join(self.bili_cache_dir, ".ffmpeg")
        os.makedirs(static_dir, exist_ok=True)
        exe_name = "ffmpeg.exe" if system == "windows" else "ffmpeg"
        probe_name = "ffprobe.exe" if system == "windows" else "ffprobe"
        static_bin = os.path.join(static_dir, exe_name)
        static_probe = os.path.join(static_dir, probe_name)

        # 之前是否已完整下载（只有两个都在才可复用）
        if os.path.isfile(static_bin) and os.path.isfile(static_probe):
            if await self._ffmpeg_binaries_work(static_bin, static_probe):
                self._append_path(static_dir)
                self._ffmpeg_ok = True
                logger.info("[VC] ✅ 使用已下载的静态 ffmpeg+ffprobe: %s", static_bin)
                return True
            logger.warning("[VC] 已下载的静态 ffmpeg 无法运行，重新下载")

        logger.info("[VC] ⬇️ 下载静态 ffmpeg → %s ...", static_bin)
        try:
            import httpx as _hx
            arch = _pf.machine().lower()

            if system == "windows":
                # Windows: gyan.dev 提供的 zip
                dl_url = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
                async with _hx.AsyncClient(follow_redirects=True, timeout=180) as c:
                    resp = await c.get(dl_url)
                    if resp.status_code == 200:
                        # 解压移出事件循环（zip 可达 100MB+，同步解压会卡住全局）
                        got = await asyncio.to_thread(
                            _extract_static_ffmpeg_windows, resp.content, static_dir
                        )
                        if got and await self._ffmpeg_binaries_work(static_bin, static_probe):
                            self._append_path(static_dir)
                            self._ffmpeg_ok = True
                            logger.info("[VC] ✅ Windows 静态 ffmpeg+ffprobe 下载完成")
                            return True
            else:
                # Linux: johnvansickle 提供的 tar.xz（同时包含 ffmpeg 与 ffprobe）
                dl_url = "https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-arm64-static.tar.xz" if arch in ("aarch64", "arm64") else "https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz"
                async with _hx.AsyncClient(follow_redirects=True, timeout=180) as c:
                    resp = await c.get(dl_url)
                    if resp.status_code == 200:
                        # 解压移出事件循环（tar.xz 可达 100MB+，同步解压会卡住全局）
                        got = await asyncio.to_thread(
                            _extract_static_ffmpeg_linux, resp.content, static_dir
                        )
                        if got and await self._ffmpeg_binaries_work(static_bin, static_probe):
                            self._append_path(static_dir)
                            self._ffmpeg_ok = True
                            logger.info("[VC] ✅ Linux 静态 ffmpeg+ffprobe 下载完成")
                            return True
        except Exception as e:
            logger.warning("[VC] 静态 ffmpeg 下载失败: %s", e)

        logger.warning("[VC] ❌ 无法获取 ffmpeg，视频压缩/抽帧/音视频合并功能不可用")
        return False

    async def initialize(self):
        if not self.enabled: return
        self._notice_fail_since = {}
        self._ledger = SentLedger(self._plugin_data_dir(), logger=logger)
        self._ledger_save_task = None
        # 后台异步安装 ffmpeg（首条日志提示用户）
        logger.info("[VC] 🔍 检查 ffmpeg...（若缺失将后台自动安装，视频压缩/抽帧需要它）")
        self._ffmpeg_task = self._spawn(self._ensure_ffmpeg_async(), name="vc_ffmpeg_setup")
        os.makedirs(self.bili_cache_dir, exist_ok=True)
        os.makedirs(self.other_cache_dir, exist_ok=True)
        await self._do_cleanup(self.bili_cache_dir, self.bili_max_cache, self.bili_cleanup, "B站")
        await self._do_cleanup(self.other_cache_dir, self.other_max_cache, self.other_cleanup, "其他")
        self._cleanup = asyncio.create_task(self._cleanup_loop())
        # 并发闸（按当前配置重建）
        self._rebuild_gates()
        logger.info("[VC] 分析=%s B站=%s | 异步分析=%s(追问异步=%s) | 并发=%d/会话 %s/全局 | 软预算=%ds",
                     self.video_analysis_enabled, self.bili_enabled,
                     self.async_analyze, self.async_followup,
                     self.max_parallel_per_chat,
                     self.max_parallel_global or "∞", self.analysis_budget_sec)
        if self.video_analysis_enabled and self.async_analyze:
            logger.info("[VC] ℹ️ 异步分析已启用：本插件的时间与框架「工具调用超时」相互独立，"
                        "即使框架工具超时小于本插件软预算（%ds）也不受影响（工具毫秒级返回）",
                        self.analysis_budget_sec)
        if self.bili_use_ai and not self.bili_cookie:
            logger.info("[VC] ℹ️ 已开启「优先B站AI总结」但未配置 B站 Cookie："
                        "该接口需要登录态才会返回内容，多数情况下会白跑一次请求再降级，可考虑关闭")

    async def terminate(self):
        if self._cleanup and not self._cleanup.done():
            self._cleanup.cancel()
            try:
                await self._cleanup
            except asyncio.CancelledError:
                pass
        # 退出前 best-effort 把已完成但还在合并窗口里的结果发出去（重载瞬间不丢）
        for sid in list(self._notice_buffer or {}):
            try:
                await asyncio.wait_for(self._flush_notices(sid), timeout=2.0)
            except Exception:
                pass
        # 先取消所有来源，再统一等待收尾，最后清表；不能只 clear 让任务裸跑。
        if self._ffmpeg_task and not self._ffmpeg_task.done():
            self._ffmpeg_task.cancel()
        for t in list(self._tasks.values()):
            if t.asyncio_task and not t.asyncio_task.done():
                t.cancel_requested = True
                t.asyncio_task.cancel()
            if t.queue_timer and not t.queue_timer.done():
                t.queue_timer.cancel()
        for nt in list(self._notice_tasks):
            if not nt.done():
                nt.cancel()
        for bt in list(self._background_tasks):
            if not bt.done():
                bt.cancel()
        for t in list(self._asr_tasks.values()):
            if not t.done():
                t.cancel()
        wait_for = {t for t in self._background_tasks if not t.done()}
        wait_for.update(t for t in self._asr_tasks.values() if not t.done())
        if wait_for:
            await asyncio.gather(*wait_for, return_exceptions=True)

        self._tasks.clear()
        self._notice_tasks.clear()
        self._background_tasks.clear()
        self._asr_tasks.clear()
        self._ffmpeg_task = None
        self._notice_buffer.clear()
        self._notice_retries.clear()
        self._notice_fail_since.clear()
        self._flushing.clear()
        self._pending.clear()
        self._sessions.clear()
        self._sid_sessions.clear()
        self._cached_videos.clear()
        self._cached_audios.clear()
        self._video_failures.clear()
        self._video_failure_times.clear()
        self._auto_sent.clear()
        self._recent_auto.clear()
        self._upload_cache.clear()
        self._locks.clear()
        self._task_seq.clear()
        self._slot_events.clear()
        self._chat_running.clear()
        self._global_running = 0
        self._bg_sem = None
        self._bg_sem_limit = 0
        save_task = self._ledger_save_task
        if save_task is not None and not save_task.done():
            save_task.cancel()
        self._ledger_save_task = None
        led = self._ledger
        if led is not None:
            try:
                await asyncio.to_thread(led.save_sync)
            except Exception:
                pass

    # ── 缓存清理（通用） ──

    @staticmethod
    def _dir_size(path: str) -> int:
        total = 0
        for root, _dirs, files in os.walk(path):
            for f in files:
                try:
                    total += os.path.getsize(os.path.join(root, f))
                except Exception:
                    pass
        return total

    def _active_cache_entries(self) -> set[str]:
        """正在生成/使用的隐藏缓存，清理时不能抢删。"""
        names = set()
        for key, task in list(self._asr_tasks.items()):
            if not task.done():
                names.add(f".asr_{key}")
                names.add(os.path.join(".transcripts", f"{key}.json"))
        return names

    def _scan_cache(self, cache_dir: str, max_files: int, cleanup_n: int, label: str = "",
                    ttl_hours: float = 0, max_total_mb: float = 0,
                    protected_names=None):
        """返回待删除相对路径，按 TTL → 总容量 → 条数叠加筛选。

        `.asr_*` 是中间产物目录，按一个条目治理；`.transcripts/*.json`
        是独立缓存文件，逐文件治理；`.ffmpeg` 与其他隐藏项继续豁免。
        """
        protected = set(protected_names or ())
        try:
            if not os.path.isdir(cache_dir):
                return []
            entries = []

            def _add_entry(name, path):
                if name in protected:
                    return
                try:
                    st = os.stat(path)
                except Exception:
                    return
                is_dir = os.path.isdir(path) and not os.path.islink(path)
                entries.append({
                    "name": name, "mtime": st.st_mtime, "is_dir": is_dir,
                    "size": st.st_size if not is_dir else self._dir_size(path),
                })

            for name in os.listdir(cache_dir):
                p = os.path.join(cache_dir, name)
                if name == ".transcripts" and os.path.isdir(p):
                    try:
                        children = os.listdir(p)
                    except Exception:
                        continue
                    for child in children:
                        if child.endswith(".json"):
                            _add_entry(os.path.join(name, child), os.path.join(p, child))
                    continue
                if name.startswith(".") and not name.startswith(".asr_"):
                    continue
                _add_entry(name, p)
            if not entries:
                return []
            entries.sort(key=lambda e: e["mtime"])
            to_del = []
            keep = entries
            if ttl_hours and ttl_hours > 0:
                cutoff = time.time() - ttl_hours * 3600
                to_del = [e for e in entries if e["mtime"] < cutoff]
                keep = [e for e in entries if e["mtime"] >= cutoff]
            if max_total_mb and max_total_mb > 0:
                limit = max_total_mb * 1024 * 1024
                total = sum(e["size"] for e in keep)
                i = 0
                while total > limit and i < len(keep):
                    to_del.append(keep[i])
                    total -= keep[i]["size"]
                    i += 1
                keep = keep[i:]
            if max_files and max_files > 0 and len(keep) > max_files:
                n = min(cleanup_n, len(keep) - max_files)
                to_del.extend(keep[:n])
            return [e["name"] for e in to_del]
        except Exception as e:
            logger.warning("[VC] 缓存[%s]扫描异常: %s", label or cache_dir, e)
            return []

    @staticmethod
    def _remove_cache_entry(path: str):
        # 符号链接只 unlink，绝不递归到链接目标。
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        else:
            os.remove(path)

    async def _do_cleanup(self, cache_dir: str, max_files: int, cleanup_n: int, label: str = "",
                          ttl_hours: float = 0, max_total_mb: float = 0, protected_names=None):
        if protected_names is None:
            protected_names = self._active_cache_entries()
        to_del = await asyncio.to_thread(
            self._scan_cache, cache_dir, max_files, cleanup_n, label,
            ttl_hours, max_total_mb, protected_names)
        if not to_del:
            return
        deleted = 0
        for name in to_del:
            # 扫描后新启动的任务也要排除；每轮删除本身都在线程外执行。
            if name in self._active_cache_entries():
                continue
            p = os.path.join(cache_dir, name)
            try:
                await asyncio.to_thread(self._remove_cache_entry, p)
                deleted += 1
            except OSError as e:
                logger.warning("[VC] 缓存删除失败[%s]: %s", p, e)
        remain = len(await asyncio.to_thread(self._scan_cache, cache_dir, 0, 0, label))
        logger.info("[VC] 缓存清理[%s]: 删%d个余%d个", label or cache_dir, deleted, remain)

    async def _cleanup_loop(self):
        while True:
            try:
                await asyncio.sleep(300)
                await self._do_cleanup(self.bili_cache_dir, self.bili_max_cache,
                                       self.bili_cleanup, "B站")
                await self._do_cleanup(self.other_cache_dir, self.other_max_cache,
                                       self.other_cleanup, "其他",
                                       ttl_hours=self.cache_ttl_hours,
                                       max_total_mb=self.cache_max_total_mb,
                                       protected_names=self._active_cache_entries())
                active_sessions = {t.session_id for t in self._tasks.values()
                                   if t.state in ("queued", "running") and t.session_id}
                stale = [k for k, v in self._sessions.items()
                         if v.is_stale(self.session_ttl) and k not in active_sessions]
                for k in stale:
                    self._sessions.pop(k, None)
                    for sl in self._sid_sessions.values():
                        if k in sl:
                            sl.remove(k)
                self._sid_sessions = {k: v for k, v in self._sid_sessions.items() if v}
                now = time.time()
                fresh = {}
                for sid, records in self._cached_videos.items():
                    kept = [c for c in records if now - c.get("ts", 0) < 1800]
                    if kept:
                        fresh[sid] = kept
                self._cached_videos = fresh
                fresh_audio = {}
                for sid, records in self._cached_audios.items():
                    kept = [c for c in records if now - c.get("ts", 0) < 1800]
                    if kept:
                        fresh_audio[sid] = kept
                self._cached_audios = fresh_audio
                for sid, recs in list(self._auto_sent.items()):
                    if isinstance(recs, dict):
                        recs = [recs]
                    kept = [r for r in recs
                            if isinstance(r, dict) and now - float(r.get("ts") or 0) <= 300]
                    if kept:
                        self._auto_sent[sid] = kept
                    else:
                        self._auto_sent.pop(sid, None)
                for sid, recs in list(self._recent_auto.items()):
                    kept = {bv: v for bv, v in recs.items() if now - float(v[0]) < 600}
                    if kept:
                        self._recent_auto[sid] = kept
                    else:
                        self._recent_auto.pop(sid, None)
                for sid, pending in list(self._pending.items()):
                    if now - float(pending.get("ts") or 0) > 600:
                        self._pending.pop(sid, None)
                for sid, ts in list(self._video_failure_times.items()):
                    if now - ts > 1800:
                        self._video_failure_times.pop(sid, None)
                        self._video_failures.pop(sid, None)
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("[VC] 缓存清理循环异常（5 分钟后继续）")

    def _sid(self, event) -> str:
        return getattr(event.session, "sid", None) or getattr(event, "sid", "") or ""

    @staticmethod
    def _is_self_message(event) -> bool:
        """判断这条消息是不是 bot 自己发的（防御用）。

        正常情况下适配器不会把自身消息上报：
        - SnowLuma / NapCat 的 reportSelfMessage 默认 false
        - 自身消息的 post_type 是 message_sent，而框架只处理 post_type == "message"

        但这两条都是"外部默认值"，万一被改（或换实现），bot 自己发的B站链接
        就会被自动钩子再发一遍 → **重复发送**。所以这里自己再挡一道。
        """
        try:
            msg = getattr(event, "message", None)
            if msg is None:
                return False
            self_id = str(getattr(msg, "self_id", "") or "")
            sender = getattr(msg, "sender", None)
            sender_id = str(getattr(sender, "user_id", "") or "")
            if self_id and sender_id and self_id == sender_id:
                return True
            raw = getattr(msg, "raw_message", None)
            if isinstance(raw, dict):
                if str(raw.get("post_type") or "") == "message_sent":
                    return True
                # 兼容：部分实现把 sender/self 放在 sender 里
                s = raw.get("sender")
                if isinstance(s, dict) and str(raw.get("self_id") or "") and \
                        str(s.get("user_id") or "") == str(raw.get("self_id")):
                    return True
        except Exception:
            pass
        return False

    @staticmethod
    def _normalize_bvid(raw) -> str:
        """把 bot 传来的值规范成 BV 号。

        bot 可能传：`BV1xx411c7mD`、带空格的、完整的视频链接、或 b23 短链文本。
        不规范化就原样发给 B站 → code=-400，报错很难懂。

        ⚠️ BV 号**大小写敏感**（实测小写会返回 -404），所以只做以下处理：
        去空白 / 从链接里抠出 BV 号 / 只把 `bv` 前缀转成大写（尾号保持原样）。
        """
        s = str(raw or "").strip()
        if not s:
            return ""
        m = re.search(r"BV[0-9A-Za-z]{10}", s)
        if m:
            return m.group(0)          # 保留原始大小写
        m2 = re.match(r"^bv([0-9A-Za-z]{10})$", s)
        if m2:
            return "BV" + m2.group(1)  # 只修前缀，尾号不猜
        return ""

    @staticmethod
    def _msg_id(event) -> str:
        """取消息 ID（用于在上下文里精确定位某条消息）。取不到就返回空串。"""
        try:
            for holder in (getattr(event, "message", None), event):
                if holder is None:
                    continue
                v = getattr(holder, "message_id", None)
                if v:
                    return str(v)
        except Exception:
            pass
        return ""

    def _recent_auto_hit(self, sid: str, cand_bvid: str = "", target: str = ""):
        """查「刚刚自动发送过 / 正在自动发送」的同一视频。

        返回 (时间戳, 标题, 状态) 或 None。
        - 默认关闭（send_dedup_enabled=False）→ 直接返回 None，完全不干预模型
        - pending：正在后台下载发送，拦（否则会发第二遍）
        - sent：开启时在 send_dedup_window_sec（默认 20s）内拦
        - failed：不拦，允许重试
        """
        if not self.send_dedup_enabled:
            return None
        window = float(self.send_dedup_window_sec or 20)
        now = time.time()
        recs = self._recent_auto.get(sid) or {}
        cand = str(cand_bvid or "").strip().upper()

        def _alive(v) -> bool:
            ts, _title, state = v
            age = now - float(ts)
            return (state == "pending" and age < 300) or (state == "sent" and age < window)

        if cand and cand in recs and _alive(recs[cand]):
            return recs[cand]
        if target:
            up = str(target).upper()
            for k, v in recs.items():
                if k and k in up and _alive(v):
                    return v
        return None

    def _mark_recent_failed(self, sid: str, bvid: str, rec: dict | None):
        """发送失败 → 放开防重发窗口，允许模型/用户重试。"""
        now = time.time()
        recs = self._recent_auto.setdefault(sid, {})
        for _k in [bvid] + list((rec or {}).get("match_keys") or []):
            _ku = str(_k).upper()
            if _ku and not _ku.startswith("HTTP") and _ku in recs:
                recs[_ku] = (now, "", "failed")

    #: QQ 系平台：OneBot（"QQ"）与官方机器人（"QQ Official"）
    _QQ_PLATFORMS = ("qq", "qq official")

    def _is_qq(self, event) -> bool:
        """是否 QQ 系平台（OneBot 或官方机器人）。"""
        return str(getattr(event.adapter, "platform", "") or "").strip().lower() in self._QQ_PLATFORMS

    def _is_onebot(self, event) -> bool:
        """是否 OneBot 系（只有它才有 send_action / get_msg 这类原始 action）。"""
        return str(getattr(event.adapter, "platform", "") or "").strip().lower() == "qq"

    @staticmethod
    def _event_can_video(event) -> bool:
        """当前适配器是否声明支持发送 video 元素（Telegram/Discord/微信/WebChat 都支持）。

        3.x 用 `supported_elements`；2.x 没有该字段，回落到 `message_types`。
        """
        try:
            els = getattr(event, "supported_elements", None)
            if els is None:  # 2.x 兼容
                els = getattr(event, "message_types", None) or []
            return "video" in {str(e).strip().lower() for e in (els or [])}
        except Exception:
            return False

    def _ok(self, event) -> bool:
        if not self.allowed_adapters: return True
        allow = {str(a).strip().lower() for a in self.allowed_adapters}
        n = str(getattr(event.adapter, "name", "") or "").strip().lower()
        p = str(getattr(event.adapter, "platform", "") or "").strip().lower()
        return n in allow or p in allow

    def _register_session(self, sess, sid):
        self._sessions[sess.session_id] = sess
        if sid not in self._sid_sessions: self._sid_sessions[sid] = []
        lst = self._sid_sessions[sid]
        if sess.session_id in lst: lst.remove(sess.session_id)
        lst.insert(0, sess.session_id)
        # M3：超上限时不直接销毁，而是「降级保留」——把内存里最贵的拼图丢掉，
        #     但留下分析结果/历史/转写，这样追问仍然可用（只是不能再问画面细节），
        #     否则第 6 个视频一来，第 1 个的会话连追问都直接 404。
        while len(lst) > self.max_session_per_user:
            old_id = lst.pop()
            old = self._sessions.get(old_id)
            if old is None:
                continue
            if old.grids_base64:
                old.grids_base64 = []
                if "已降级" not in (old.analysis_mode or ""):
                    old.analysis_mode = (old.analysis_mode or "") + "(已降级:拼图已回收)"
                logger.info("[VC] 会话 %s 超出保留上限，已回收拼图（分析文本仍可用于追问）",
                            old_id)
            else:
                self._sessions.pop(old_id, None)

    def _get_by_session_id(self, sid):
        return self._sessions.get(sid)

    def _list_sessions(self, sid):
        return [self._sessions[s] for s in self._sid_sessions.get(sid, []) if s in self._sessions]

    def _session_lock(self, key: str) -> asyncio.Lock:
        """按 key 串行化（M4：原先 _locks 定义了却从未使用）。

        用于「同一会话 + 同一视频」的并发重活（时间段分析要写同一个 work 父目录），
        避免两个任务同时写盘互相踩。不同 key 之间互不影响。
        """
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        # 顺手清理无人持有的锁，避免长期运行后无限增长
        if len(self._locks) > 512:
            for k in [k for k, v in self._locks.items()
                      if not v.locked() and not getattr(v, "_waiters", None)
                      and k != key][:256]:
                self._locks.pop(k, None)
        return lock

    def _compression_cache_path(self, base_dir: str, prefix: str, src: str,
                                max_width: int, crf: int) -> str:
        st = os.stat(src)
        raw = (f"{os.path.abspath(src)}:{st.st_size}:{st.st_mtime_ns}:"
               f"{max_width}:{crf}")
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        stem = re.sub(r"[^\w.\-]+", "_", Path(src).stem)[:48] or "video"
        return os.path.join(base_dir, f"{prefix}_{stem}_{digest}.mp4")

    async def _compress_cached(self, src: str, out_path: str,
                               max_width: int, crf: int) -> str:
        """同源同参数复用完整压缩结果；并发同键只转码一次。"""
        async with self._session_lock(f"compress:{out_path}"):
            if os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
                info = await get_video_info_async(out_path)
                if float(info.get("duration") or 0) > 0:
                    return out_path
            return await compress_video(src, out_path, max_width=max_width, crf=crf)

    # ══════════════════════════════════════════════════════════════
    #  异步分析任务系统（v1.17.0）
    #
    #  脱钩三重保证：
    #    L1 提交路径：工具只建任务即返回，永不 await 分析体（毫秒级）
    #    L2 计时干扰：分析重活全部离开事件循环（to_thread / executor），
    #                 否则会拖住全局计时器（包括框架的工具超时）
    #    L3 软预算  ：即使工具协程被框架取消，任务依然存活并最终通告
    # ══════════════════════════════════════════════════════════════

    def _rebuild_gates(self):
        """按当前配置重建并发闸（仅用于分析任务；追问不计入）

        用「显式计数 + 事件唤醒」而不是 Semaphore：因为提交时要**同步地**
        判断这次是「立即开跑」还是「排队」，Semaphore 的 acquire 是异步的，
        提交瞬间读到的状态会误导文案（曾导致首次分析被误报成「已排队」）。
        """
        self._chat_running.clear()
        self._global_running = 0
        self._slot_events: dict[str, asyncio.Event] = {}
        if not hasattr(self, "_slot_events") or self._slot_events is None:
            self._slot_events = {}

    def _slot_event(self, sid: str) -> asyncio.Event:
        e = self._slot_events.get(sid)
        if e is None:
            e = asyncio.Event()
            self._slot_events[sid] = e
        return e

    def _try_reserve(self, sid: str) -> bool:
        """同步尝试占一个分析槽（成功返回 True 并已计数）"""
        if self._running_count(sid) >= self.max_parallel_per_chat:
            return False
        if self.max_parallel_global > 0 and self._global_running >= self.max_parallel_global:
            return False
        self._chat_running[sid] = self._running_count(sid) + 1
        self._global_running += 1
        return True

    def _release_slot(self, sid: str):
        if self._running_count(sid) > 0:
            self._chat_running[sid] = self._running_count(sid) - 1
        if self._global_running > 0:
            self._global_running -= 1
        # 释放的可能不仅是本会话槽，也可能是全局槽。只唤醒同会话会让
        # 其他会话在已有空位时仍白等 0.5s 轮询；唤醒全部后仍由计数闸裁决。
        for ev in list(self._slot_events.values()):
            ev.set()

    def _new_task_id(self, sid: str) -> str:
        n = int(self._task_seq.get(sid, 0)) + 1
        self._task_seq[sid] = n
        return f"V{n % 10000}"

    def _spawn(self, coro, name: str = "") -> asyncio.Task:
        """创建后台任务并持有强引用（否则可能被 GC 提前回收）。"""
        t = asyncio.create_task(coro, name=name or "vc_bg")
        self._background_tasks.add(t)

        def _done(task, _name=name or "vc_bg"):
            self._background_tasks.discard(task)
            if task.cancelled():
                return
            exc = task.exception()
            if exc is not None:
                logger.warning("[VC] 后台任务异常(%s): %s", _name, exc)

        t.add_done_callback(_done)
        return t

    def _running_count(self, sid: str) -> int:
        return int(self._chat_running.get(sid, 0))

    def _task_desc_line(self, task: VideoTask) -> str:
        parts = [f"任务号: {task.task_id}"]
        if task.title:
            t = task.title
            parts.append(t if t.startswith("《") else f"《{t}》")
        if task.detail and task.detail != task.title:
            parts.append(task.detail)
        return " | ".join(parts)

    def _prune_tasks(self):
        """清理过期任务记录及不再使用的会话序号/事件。"""
        cutoff = time.time() - self.task_keep_minutes * 60
        for tid in [k for k, v in self._tasks.items()
                    if v.state in ("done", "failed", "rejected", "cancelled")
                    and (v.finished_at or v.created_at) < cutoff]:
            self._tasks.pop(tid, None)
        live_sids = {t.sid for t in self._tasks.values()}
        for sid in list(self._task_seq):
            if sid not in live_sids:
                self._task_seq.pop(sid, None)
        for sid in list(self._slot_events):
            if sid not in live_sids and self._running_count(sid) <= 0:
                self._slot_events.pop(sid, None)
        for sid in list(self._chat_running):
            if sid not in live_sids and self._running_count(sid) <= 0:
                self._chat_running.pop(sid, None)

    # ── 提交（L1：永不阻塞） ──

    def _submit_task(self, sid: str, kind: str, title: str, detail: str,
                     runner, dup_key: str = "", media_kind: str = "video") -> VideoTask:
        """建任务并立刻返回。runner 是真正的执行体（callable → coroutine）。

        并发闸：只对 first / segment 生效；followup 直接执行（你的决策）。
        """
        self._prune_tasks()
        task = VideoTask(self._new_task_id(sid), sid, kind, title, detail,
                         dup_key=dup_key, media_kind=media_kind)
        # 短号按会话生成，可能跨会话相同；内部键必须独立唯一。
        self._tasks[uuid.uuid4().hex] = task

        if kind == "followup":
            task.state = "running"
            task.started_at = time.time()
            task.progress = "正在回答追问"
            task.reserved = False
            task.asyncio_task = self._spawn(self._run_task(task, runner, use_gate=False),
                                            name=f"vc_task_{task.task_id}")
            return task

        # 关键：**同步**决定「立即开跑」还是「排队」，让文案与事实一致
        if self._try_reserve(sid):
            task.state = "running"
            task.started_at = time.time()
            task.progress = "正在处理"
            task.reserved = True
        else:
            task.state = "queued"
            task.progress = "已排队"
            task.reserved = False
        task.asyncio_task = self._spawn(self._run_task(task, runner, use_gate=True),
                                        name=f"vc_task_{task.task_id}")
        # 排队超时看门狗
        if task.state == "queued" and self.queue_timeout_sec > 0:
            task.queue_timer = self._spawn(self._queue_watchdog(task),
                                           name=f"vc_queue_{task.task_id}")
        return task

    async def _queue_watchdog(self, task: VideoTask):
        try:
            await asyncio.sleep(self.queue_timeout_sec)
        except asyncio.CancelledError:
            return
        if task.state != "queued":
            return
        # 排队超时 → 拒绝该任务（不静默丢失）
        task.state = "rejected"
        task.error = (f"本会话已有 {self.max_parallel_per_chat} 个视频在分析"
                      f"（每会话上限 {self.max_parallel_per_chat}），"
                      f"排队等待超过 {self.queue_timeout_sec} 秒仍未轮到")
        task.finished_at = time.time()
        task.progress = "排队超时未执行"
        if task.asyncio_task and not task.asyncio_task.done():
            task.asyncio_task.cancel()
        await self._notify_done(task)

    async def _run_task(self, task: VideoTask, runner, use_gate: bool):
        """任务执行体：等待槽位（若已占则跳过）→ 跑 runner → 释放 → 通告。

        注意：**不在这里 await 工具协程**。真正调用方是 _await_or_handoff()。
        """
        hard_task = None
        try:
            if use_gate and not task.reserved:
                # 排队中：等槽位事件，直到有位置或任务被判超时/取消
                while task.state == "queued" and not task.cancel_requested:
                    ev = self._slot_event(task.sid)
                    ev.clear()
                    try:
                        await asyncio.wait_for(ev.wait(), timeout=0.5)
                    except asyncio.TimeoutError:
                        pass
                    if task.state != "queued":
                        return
                    if self._try_reserve(task.sid):
                        task.reserved = True
                        break
                if task.state != "queued" or not task.reserved:
                    return
                task.state = "running"
                task.started_at = time.time()
                task.progress = "正在处理"

            # 硬上限（默认 0 = 不设）：真正的强制中止。
            # ⚠️ 不能在这里 return —— 那会跳过末尾的 _notify_done，
            #    失败就再也不会告诉用户。用标记位走到统一收尾。
            result = None
            if self.pipeline_hard_timeout_sec > 0:
                hard_task = asyncio.ensure_future(runner(task))
                try:
                    result = await asyncio.wait_for(
                        asyncio.shield(hard_task),
                        timeout=self.pipeline_hard_timeout_sec)
                except asyncio.TimeoutError:
                    hard_task.cancel()
                    try:
                        await hard_task
                    except (asyncio.CancelledError, Exception):
                        pass
                    task.state = "failed"
                    task.error = (f"超过硬上限 {self.pipeline_hard_timeout_sec} 秒仍未完成，已中止"
                                  f"（下载 / 抽帧 / 模型响应某一步卡住）")
                    task.progress = "已中止（超过硬上限）"
                    task.finished_at = time.time()
                    logger.warning("[VC] 任务 %s 超过硬上限 %ds，已强制中止",
                                   task.task_id, self.pipeline_hard_timeout_sec)
            else:
                result = await runner(task)

            if task.state == "running":
                task.state = "done"
                task.result = result or ""
                task.finished_at = time.time()
        except asyncio.CancelledError:
            if hard_task and not hard_task.done():
                hard_task.cancel()
            # ⚠️ 排队看门狗会先把状态标成 rejected 再 cancel 这里 ——
            #    不能无条件覆盖成 cancelled，否则通告会误报成
            #    「任务已取消（插件重载或服务关闭）」
            if task.state not in ("rejected", "failed", "done"):
                task.state = "cancelled"
                task.error = task.error or "任务已取消（插件重载或服务关闭）"
                task.finished_at = task.finished_at or time.time()
            raise
        except Exception as e:
            logger.exception("[VC] 任务 %s 执行异常", task.task_id)
            task.state = "failed"
            task.error = f"{type(e).__name__}: {e}"
            task.finished_at = time.time()
        finally:
            # 统一收尾：状态兜底 + 归还槽位 + 取消排队看门狗
            if task.state == "running":
                task.state = "failed"
                task.error = task.error or "任务未正常结束"
                task.finished_at = time.time()
            if getattr(task, "reserved", False):
                self._release_slot(task.sid)
                task.reserved = False
            task.slot_released = True
            if task.queue_timer and not task.queue_timer.done():
                task.queue_timer.cancel()

        if task.state in ("done", "failed", "rejected"):
            await self._notify_done(task)

    def _task_summary_line(self, task: VideoTask) -> str:
        """头部信息行（通告用）"""
        bits = []
        if task.title:
            bits.append(task.title if task.title.startswith("《") else f"《{task.title}》")
        if task.detail:
            bits.append(task.detail)
        return " | ".join(bits)

    # ── 完成通告（合并窗口，减少 LLM 轮次） ──

    async def _notify_done(self, task: VideoTask):
        """把已完成的任务放进合并缓冲，并在窗口后统一发出。"""
        if task.notified:
            return
        task.notified = True
        self._notice_buffer.setdefault(task.sid, []).append(task)
        if self.notice_coalesce_sec <= 0:
            await self._flush_notices(task.sid)
            return
        self._ensure_flush_task(task.sid)

    def _ensure_flush_task(self, sid: str):
        # 正在 flush 中：它会循环把新到达的任务一并取走，不必再排一个
        if sid in self._flushing:
            return
        name = f"vc_notice_{sid}"
        for t in list(self._notice_tasks):
            if t.done():
                self._notice_tasks.discard(t)
                continue
            if t.get_name() == name:
                return
        nt = self._spawn(self._notice_flush_later(sid), name=name)
        self._notice_tasks.add(nt)
        nt.add_done_callback(self._notice_tasks.discard)

    def _schedule_notice_retry(self, sid: str):
        """发布失败后保留结果并退避重试。

        前 5 次：5/10/20/40/60s 快速退避；之后进入 60s 低频重试，最多 30 分钟
        （适配器重连/热重载恢复后，已完成结果最迟 60s 内送达，不永久滞留）。
        """
        now = time.time()
        since = self._notice_fail_since.setdefault(sid, now)
        count = self._notice_retries.get(sid, 0) + 1
        if count > 5 and now - since >= 1800:
            # 上一轮失败周期已超过 30 分钟：为新到的结果重新开始一轮快速重试
            logger.warning("[VC] 通告失败周期超过 30 分钟 → %s；为新结果重置重试计数", sid)
            count = 1
            self._notice_fail_since[sid] = now
        self._notice_retries[sid] = count
        if count > 5:
            delay = 60.0
        else:
            delay = min(60.0, 5.0 * (2 ** (count - 1)))
        name = f"vc_notice_retry_{sid}"
        for t in list(self._notice_tasks):
            if not t.done() and t.get_name() == name:
                return
        nt = self._spawn(self._notice_flush_later(sid, delay), name=name)
        self._notice_tasks.add(nt)
        nt.add_done_callback(self._notice_tasks.discard)

    async def _notice_flush_later(self, sid: str, delay: float | None = None):
        try:
            await asyncio.sleep(self.notice_coalesce_sec if delay is None else delay)
        except asyncio.CancelledError:
            return
        await self._flush_notices(sid)

    async def _flush_notices(self, sid: str):
        """发布缓冲通告；失败时按原顺序回队列并退避重试，绝不静默丢结果。"""
        if sid in self._flushing:
            return
        self._flushing.add(sid)
        retry = False
        try:
            for _ in range(6):
                tasks = self._notice_buffer.pop(sid, []) or []
                if not tasks:
                    return
                text = self._compose_notice(tasks)
                if not text:
                    continue
                try:
                    await self.ctx.publish_notice(sid, MessageChain([Text(text)]),
                                                  is_mentioned=True)
                    self._notice_retries.pop(sid, None)
                    self._notice_fail_since.pop(sid, None)
                    logger.info("[VC] 已回灌分析完成通告（%d 条任务）→ %s", len(tasks), sid)
                except Exception:
                    # 新到的任务排在后面，当前这批必须留在最前面，避免乱序。
                    self._notice_buffer[sid] = tasks + self._notice_buffer.get(sid, [])
                    retry = True
                    logger.exception("[VC] 回灌分析通告失败（结果已保留，将退避重试）")
                    break  # return 会跳过 finally 后的重试调度
        finally:
            self._flushing.discard(sid)
        if retry:
            self._schedule_notice_retry(sid)
        elif self._notice_buffer.get(sid):
            self._ensure_flush_task(sid)

    def _compose_notice(self, tasks: list) -> str:
        """把一批已完成任务组装成一条通告文本"""
        done = [t for t in tasks if t.state == "done"]
        failed = [t for t in tasks if t.state == "failed"]
        rejected = [t for t in tasks if t.state == "rejected"]
        cancelled = [t for t in tasks if t.state == "cancelled"]
        parts = []
        if done:
            parts.append(self._notice_success(done))
        for t in failed:
            parts.append(self._notice_failure(t))
        for t in rejected:
            parts.append(self._notice_rejected(t))
        if cancelled:
            parts.append("【系统通知 · 视频分析已取消】\n"
                         "任务被取消（插件重载或服务关闭）。如果是插件重载导致的，"
                         "请告知用户稍后重新发起即可。")
        return "\n\n".join(p for p in parts if p)

    def _notice_success(self, tasks: list) -> str:
        """成功通告：多条任务合并成一条，避免连开多轮对话。"""
        head = [self._notice_head(tasks)]
        for t in tasks:
            line = f"{t.task_id}: " + (self._task_summary_line(t) or t.kind)
            line += f" | 用时 {int(t.elapsed)} 秒"
            if t.session_id:
                line += f" | session_id={t.session_id}"
            head.append(line)
        body = []
        for t in tasks:
            if len(tasks) == 1:
                body.append(t.result)
            else:
                body.append(f"—— {t.task_id} ——\n{t.result}")
        tail = ("用你自己的语气把结果讲给用户听（可精简、可加点评），"
                "不要提「系统通知/后台任务/任务号」，也不要重发视频。")
        if any(t.session_id for t in tasks):
            tail += "用户可用上面的 session_id 继续追问，不必重发。"
        return "\n".join(head) + "\n━━━\n" + "\n\n".join(body) + "\n━━━\n" + tail

    @staticmethod
    def _notice_head(tasks: list) -> str:
        """通告头：全是音频任务时写「音频分析完成」，否则保持原文案（音视频混合也用原文案）。

        为什么只在全音频时改：既有文案已被测试与用户习惯依赖，
        只在明确是音频链路时区分，避免无谓改动。
        """
        kinds = {getattr(t, "media_kind", "video") for t in tasks}
        if kinds == {"audio"}:
            return "【系统通知 · 音频分析完成】"
        return "【系统通知 · 视频分析完成】"

    def _notice_failure(self, task: VideoTask) -> str:
        reason = task.error or "未知原因"
        hint = ""
        low = reason.lower()
        if "超时" in reason or "timeout" in low:
            hint = ("建议: 稍后重试；若反复失败，可能是网络问题，"
                    "或该视频需要登录权限（会员/充电视频需配 B站 Cookie）")
        elif "cookie" in low or "登录" in reason or "权限" in reason:
            hint = "建议: 该视频可能需要登录权限，可在插件设置里配置 B站 Cookie 后重试"
        elif "过大" in reason or "时长" in reason or "上限" in reason:
            hint = "建议: 换更短的视频，或在「安全限制」里放宽对应上限"
        elif "模型" in reason or "api" in low or "401" in reason or "403" in reason:
            hint = "建议: 检查模型组的 API Key / 地址是否正确、余额是否充足"
        else:
            hint = "建议: 稍后重试；若反复失败请查看运行日志"
        text = ("【系统通知 · 视频分析失败】\n"
                f"{task.task_id}: {self._task_summary_line(task)} | 原因: {reason}\n{hint}\n"
                "──────────────────────\n"
                "把原因和建议转述给用户，不要提「系统通知」，也不要立刻反复重试同一个视频。")
        return text

    def _notice_rejected(self, task: VideoTask) -> str:
        return ("【系统通知 · 视频分析未执行】\n"
                f"{task.task_id}: {self._task_summary_line(task)} | 原因: {task.error}\n"
                "建议: 等前面几个完成后再发一次\n"
                "──────────────────────\n"
                "把情况和建议告诉用户。")

    # ── L3：软预算交接 ──

    async def _await_or_handoff(self, task: VideoTask, budget: float):
        """原地最多等 budget 秒。

        返回 ("done", 结果文本) / ("failed", 错误) / ("handoff", None) 三态 ——
        **不能用 None 同时表示「失败」和「转后台」**（曾导致分析失败被误报成
        「还在看，再等一下」，用户永远等不到结果）。

        ⚠️ 排队看门狗在拒绝任务时会 cancel 任务本体，而这里 shield 住的就是它
        ⇒ 等待会抛 CancelledError。**这时不能往上传**（框架会判成工具失败），
        要识别成「任务已被拒绝」并正常返回文案。
        """
        body = task.asyncio_task
        if body is None:
            return ("failed", "任务未启动")
        waiter = asyncio.shield(body)
        try:
            await asyncio.wait_for(waiter, timeout=max(0.1, budget))
        except asyncio.TimeoutError:
            task.budget_exceeded = True
            task.progress = "已超过软预算，转后台继续"
            logger.info("[VC] 任务 %s 超过软预算 %.0fs，转后台继续（不中断）",
                        task.task_id, budget)
            return ("handoff", None)
        except asyncio.CancelledError:
            # 区分两种来源：
            #   ① 任务本体被「排队看门狗」取消 → 这是正常业务结果，正常返回文案
            #   ② 外层（框架的 wait_for）取消我们 → 任务必须继续活着（L3），往上抛
            if task.state in ("rejected", "failed", "cancelled"):
                logger.info("[VC] 任务 %s 已被取消/拒绝，向工具返回明确原因", task.task_id)
                return ("failed", task.error or "任务未执行")
            # 框架的 wait_for 掐断了工具协程 —— 任务必须继续活着（L3）
            task.budget_exceeded = True
            task.progress = "框架工具超时，已转后台继续"
            logger.info("[VC] 任务 %s 的工具调用被框架取消，任务已转后台继续（不影响结果）",
                        task.task_id)
            raise
        if task.state == "done":
            return ("done", task.result)
        if task.state == "rejected":
            return ("failed", task.error or "排队超时未执行")
        return ("failed", task.error or "未知原因")

    # ── 提交文案 ──

    def _ack_submitted(self, task: VideoTask, parallel_now: int) -> str:
        total = self.max_parallel_per_chat
        if getattr(task, "media_kind", "video") == "audio":
            # 音频没有抽帧/转写这两步：说清实际链路，避免模型向用户许诺"抽帧"
            return (
                f"✅ 已开始分析音频（后台进行）\n"
                f"{self._task_desc_line(task)}\n"
                f"本会话并行: {max(1, parallel_now)}/{total}\n"
                "──────────────────────\n"
                "正在后台处理（读取音频 → 交给能听音频的模型），完成后结果会自动交给你。\n"
                "现在只用一两句话告诉用户「正在听，稍等一下」。"
                "不要猜音频内容、不要重复调用本工具、不要提「后台/系统/任务号」。"
            )
        return (
            f"✅ 已开始分析视频（后台进行）\n"
            f"{self._task_desc_line(task)}\n"
            f"本会话并行: {max(1, parallel_now)}/{total}\n"
            "──────────────────────\n"
            "正在后台处理（下载 → 抽帧 → 语音转写），完成后结果会自动交给你。\n"
            "现在只用一两句话告诉用户「正在看，稍等一下」。"
            "不要猜视频内容、不要重复调用本工具、不要提「后台/系统/任务号」。"
        )

    def _ack_queued(self, task: VideoTask) -> str:
        pos = 1 + sum(1 for t in self._tasks.values()
                      if t.sid == task.sid and t.state == "queued"
                      and t.created_at < task.created_at)
        return (
            f"🕐 已排队（本会话正在分析 {self.max_parallel_per_chat} 个视频，"
            f"达到上限 {self.max_parallel_per_chat}）\n"
            f"{self._task_desc_line(task)} | 排队第 {pos} 位"
            f" | 最长等待 {self.queue_timeout_sec} 秒\n"
            "──────────────────────\n"
            "用一句话告诉用户「前面的还在处理，排到了就立刻开始」，不要重复调用本工具。"
        )

    def _ack_handoff(self, task: VideoTask) -> str:
        return (
            f"⏳ 分析仍在进行（已超过 {self.analysis_budget_sec} 秒），已转后台继续，不会中断。\n"
            f"{self._task_desc_line(task)} | 进度: {task.progress}\n"
            "──────────────────────\n"
            "用一句话告诉用户「这个视频比较大，还在看，再等一下」，不要重复调用本工具。"
        )

    # ── 自动发送B站链接（对标音频条 auto_send_link，0 token） ──

    @on.im_message(priority=Priority.HIGH)
    async def _auto_send_hook(self, event: KiraMessageEvent, *_):
        if not self.enabled or not self.auto_send_link:
            return
        if not self.bili_enabled: return
        if self.auto_send_allowed_sid and event.session.sid not in self.auto_send_allowed_sid:
            return
        # QQ 走专用发送路径；其它平台只要适配器声明支持 video 就同样开放
        if not self._is_qq(event) and not self._event_can_video(event):
            return
        # 插件自己的 publish_notice（is_notice=True）不触发自动发送（避免自循环）
        if getattr(getattr(event, "message", None), "is_notice", False):
            return
        # 防御：bot 自己发的消息（有些实现会上报）绝不能触发自动发送
        if self._is_self_message(event):
            return
        sid = event.session.sid or ""
        if not sid:
            return

        bvid = ""
        _diag = self.auto_send_dry_run
        if _diag:
            logger.info("[VCDIAG] 1/6 hook 进入 sid=%s", sid)
        text = _collect_chain_text(event.message.chain)
        if _diag:
            logger.info("[VCDIAG] 2/6 文本收集完成 len=%d", len(text))

        # 只认「明确的 B站链接」；先做廉价预筛，避免在 base64/长文本上白跑正则
        if "bilibili" in text or "b23.tv" in text:
            m = re.search(r'https?://(?:www\.|m\.)?bilibili\.com/video/(BV[0-9A-Za-z]{10})',
                          text, re.I)
            if m:
                bvid = m.group(1)
                if bvid[:2].lower() == "bv":
                    bvid = "BV" + bvid[2:]

        short_url = ""
        if not bvid and "b23.tv" in text:
            m2 = re.search(r'https?://b23\.tv/([0-9A-Za-z]+)', text)
            if m2:
                short_url = m2.group(0)

        # 兜底：链里有非 Text 元素（卡片/小程序等）时才扫 raw_message（只查短字符串）
        if not bvid and not short_url:
            try:
                chain_items = list(getattr(event.message, "chain", None) or [])
                if any(not isinstance(ele, Text) for ele in chain_items):
                    raw = getattr(event, "raw_message", None)
                    if raw is None and hasattr(event, "message"):
                        raw = getattr(event.message, "raw_message", None)
                    if raw is None and hasattr(event, "message") and hasattr(event.message, "source_message"):
                        raw = getattr(event.message, "source_message", None)
                    if raw is not None:
                        b2, u2 = _find_link_in_obj(raw)
                        bvid = b2 or ""
                        short_url = u2 or ""
            except Exception:
                pass

        if not bvid and not short_url:
            return
        match_keys = []
        if bvid:
            match_keys.append(bvid)
        m2 = re.search(r'b23\.tv/([0-9A-Za-z]+)', text)
        if m2:
            match_keys.append(m2.group(1))
        if short_url:
            match_keys.append(short_url)
        match_keys = list(dict.fromkeys(match_keys))
        mid = self._msg_id(event)
        logger.info("[VCDIAG] 3/6 检测到B站视频 bvid=%s keys=%s", bvid or "(短链待解析)", match_keys)
        logger.info("[VC] auto_send 检测到B站视频: %s（匹配键=%s）", bvid or short_url, match_keys)
        if self.auto_send_dry_run:
            logger.info("[VCDIAG] dry_run=开 → 只检测不发送，到此为止")
            return
        # 标注记录必须在发送之前就写好：LLM 请求最早在 debounce 后发生，
        # 下载通常要十几秒，等发送完成再写就赶不上当轮。
        rid = uuid.uuid4().hex
        recs = self._auto_sent.setdefault(sid, [])
        if isinstance(recs, dict):
            recs = [recs]
            self._auto_sent[sid] = recs
        recs.append({
            "rid": rid, "state": "pending", "bvid": bvid, "title": "", "file_path": "",
            "match_keys": match_keys, "message_id": mid, "ts": time.time(),
            "injected": False, "attempted": False, "trigger": "link",
            "source": short_url or bvid,
        })
        if len(recs) > 8:            # 每会话只留最近 8 条，防止无界
            del recs[: len(recs) - 8]
        # 占位：发送期间刚好被 @ 问这个视频也能找到来源；两条链接时保留最新
        self._pending[sid] = {"url": f"https://www.bilibili.com/video/{bvid}" if bvid else short_url,
                              "source": "auto_send", "ts": time.time(),
                              "bvid": bvid, "rid": rid}
        # 防重发窗口从「检测到」就开始：下载期间模型若调 send_video 会被拦下。
        _now = time.time()
        _recs = self._recent_auto.setdefault(sid, {})
        if bvid:
            _recs[bvid.upper()] = (_now, "", "pending")
        for _k in match_keys:
            _ku = str(_k).upper()
            if _ku and not _ku.startswith("HTTP") and not _ku.startswith("BV"):
                _recs[_ku] = (_now, "", "pending")
        self._spawn(self._auto_send_do(rid, bvid, short_url,
                                       adapter_name=event.adapter.name, sid=sid,
                                       match_keys=match_keys),
                    name="vc_auto_send")
        logger.info("[VCDIAG] 4/6 后台任务已创建（hook 返回，不再占用消息处理）")

    async def _auto_send_do(self, rid: str, bvid: str, short_url: str = "",
                            adapter_name: str = "", sid: str = "",
                            match_keys: list | None = None):
        """后台发送：先解析短链再发送，全程不阻塞消息管线。

        标注记录已在 _auto_send_hook 里以 state="pending" 写好（保证当轮 LLM
        一定能看到），这里只负责把状态推进到 sent / failed，并记录防重发窗口。
        """
        def _rec() -> dict:
            recs = self._auto_sent.get(sid) or []
            if isinstance(recs, dict):
                recs = [recs]
            for r in recs:
                if isinstance(r, dict) and r.get("rid") == rid:
                    return r
            return {}

        try:
            if not bvid and short_url:
                try:
                    bvid = await extract_bvid(short_url, self.dl_timeout)
                except Exception as e:
                    logger.info("[VC] b23 短链解析失败: %s (%s)", short_url, e)
            if not bvid:
                logger.warning("[VC] auto_send 未解析出 BV 号: %s", short_url or match_keys)
                rec = _rec()
                if rec:
                    rec.update(state="failed", reason="短链解析失败", ts=time.time())
                self._mark_recent_failed(sid, bvid, {"match_keys": match_keys or (rec or {}).get("match_keys") or []})
                pend = self._pending.get(sid) or {}
                if pend.get("rid") == rid:
                    self._pending.pop(sid, None)
                return
            rec = _rec()
            if rec:
                rec["bvid"] = bvid
                keys = list(rec.get("match_keys") or [])
                if bvid not in keys:
                    keys.append(bvid)
                rec["match_keys"] = keys
                rec["source"] = short_url or bvid
            pend = self._pending.get(sid) or {}
            if pend.get("rid") == rid:
                pend["bvid"] = bvid
                pend["url"] = f"https://www.bilibili.com/video/{bvid}"
            # 预取标题：让 1.5s 时的标注尽量带上《标题》；限时 8s，失败不影响发送。
            info = None
            try:
                info = await get_bili_info(bvid, self.bili_cookie,
                                           timeout=BILI_INFO_QUICK_TIMEOUT)
                rec = _rec()
                if rec and info.get("title"):
                    rec["title"] = str(info["title"])
            except Exception:
                info = None
            logger.info("[VCDIAG] 5/6 后台任务开始 bvid=%s sid=%s", bvid, sid)
            reply = await self._send_video_by_bvid(None, bvid, sid=sid,
                                                   adapter_name=adapter_name, info=info,
                                                   trigger="link", source=short_url or bvid)
            logger.info("[VCDIAG] 6/6 发送函数返回: %s", str(reply)[:80])
            rec = _rec()
            if reply and reply.startswith("✅"):
                title = bvid
                for line in reply.split("\n"):
                    if "已发送：" in line:
                        title = line.split("已发送：")[-1].strip()
                if rec:
                    rec.update(state="sent", bvid=bvid, title=title,
                               file_path=reply.split("本地路径:")[-1].strip() if "本地路径:" in reply else "",
                               ts=time.time())
                _now = time.time()
                _recs = self._recent_auto.setdefault(sid, {})
                _all_keys = [bvid] + list(match_keys or []) + list((rec or {}).get("match_keys") or [])
                for _k in dict.fromkeys(str(x) for x in _all_keys if x):
                    _ku = _k.upper()
                    if _ku and not _ku.startswith("HTTP"):
                        _recs[_ku] = (_now, title, "sent")
            elif reply:
                logger.warning("[VC] auto_send 未成功: %s", reply)
                if rec:
                    rec.update(state="failed", reason=str(reply)[:120], ts=time.time())
                self._mark_recent_failed(sid, bvid, {"match_keys": match_keys or (rec or {}).get("match_keys") or []})
                pend = self._pending.get(sid) or {}
                if pend.get("rid") == rid:
                    self._pending.pop(sid, None)
        except Exception as e:
            logger.warning("[VC] auto_send 异常: %s", e)
            rec = _rec()
            if rec:
                rec.update(state="failed", reason=str(e)[:120], ts=time.time())
            self._mark_recent_failed(sid, bvid, {"match_keys": match_keys or (rec or {}).get("match_keys") or []})
            pend = self._pending.get(sid) or {}
            if pend.get("rid") == rid:
                self._pending.pop(sid, None)

    # ── 批次阶段缓存（避免群里与 bot 无关的视频也被下载+转写） ──

    @on.im_batch_message(priority=Priority.LOW)
    async def _on_batch_cache(self, event, *_):
        """消息合并成批次（确定要送给 bot）后，才按 cache_scope 决定要不要缓存+转写。

        - mentioned：只处理「被 @ / 引用 / 唤醒」的消息里的视频（默认，最省）
        - batch    ：处理批次里所有消息的视频
        - all      ：已在 _detect 阶段逐条缓存，这里不重复做

        优先级 LOW：批次若被更早的插件 stop 掉，本钩子根本不会执行。
        """
        if not self.enabled or not self.auto_cache_video: return
        if self.cache_scope == "all": return
        if not self._ok(event): return
        sid = self._sid(event)
        if not sid: return
        try:
            msgs = list(getattr(event, "messages", None) or [])
        except Exception:
            return
        if self.cache_scope == "mentioned":
            msgs = [m for m in msgs if getattr(m, "is_mentioned", False)]
        for m in msgs:
            try:
                for ele in self._iter_videos(getattr(m, "chain", None)):
                    f = str(getattr(ele, "file", "") or "")
                    nm = str(getattr(ele, "name", "") or "")
                    if f.startswith(("http://", "https://")):
                        self._spawn(self._cache_then_transcribe(sid, f, nm), name="vc_cache")
                    elif os.path.isfile(f):
                        self._remember_cached(sid, os.path.basename(f), f, f)
                # 纯音频：同样按 cache_scope 缓存（只下载，不跑 ASR —— 框架已做过 STT）
                if self.audio_enabled_basic:
                    for ele in self._iter_audios(getattr(m, "chain", None)):
                        f = str(getattr(ele, "file", "") or "")
                        nm = str(getattr(ele, "name", "") or "")
                        mime = str(getattr(ele, "mime", "") or "")
                        if f.startswith(("http://", "https://")):
                            self._spawn(self._bg_capture_audio(sid, f, nm), name="vc_cache_audio")
                        elif os.path.isfile(f):
                            self._remember_cached(sid, os.path.basename(f), f, f, audio=True)
                        elif f:
                            # QQ 的 Record 是 base64 内联数据（没有 URL）→ 落盘才能交给模型
                            self._spawn(self._bg_capture_audio(
                                sid, f, nm, inline=True, mime=mime), name="vc_cache_audio")
            except Exception:
                continue

    async def _bg_capture_audio(self, sid: str, src: str, name: str = "",
                                inline: bool = False, mime: str = ""):
        """后台缓存音频（挂后台闸，避免连发多个音频时把 CPU/带宽打满）。

        inline=True 表示 src 是 base64 内联数据（QQ 的 Record），落盘后登记。
        异常一律吞掉：缓存失败不能让后台任务带着未处理异常退出。
        """
        async with self._bg_gate():
            try:
                if inline:
                    await self._cache_inline_audio(sid, src, mime=mime, name=name)
                else:
                    await self._cache_incoming_audio(sid, src, name)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning("[VC] 后台音频缓存异常: %s", e)

    # ── 已直发的 LLM 上下文标注（对齐音频条 inject_auto_sent_note） ──

    @staticmethod
    def _auto_sent_note(sent: dict) -> str:
        """生成标注文案（只陈述事实，不写祈使句；pending 不宣称已发送）。"""
        bvid = str(sent.get("bvid") or "")
        title = str(sent.get("title") or "")
        label = f"《{title}》" if title else ""
        bv = f"（{bvid}）" if bvid else ""
        state = str(sent.get("state") or "")
        if state == "failed":
            return (f"\n[系统提示：该B站视频{label}{bv}自动发送失败"
                    f"（{sent.get('reason') or '未知原因'}）]")
        if state == "pending":
            return f"\n[系统提示：该B站视频{label}{bv}已由插件接管，将自动下载并发送]"
        return f"\n[系统提示：该B站视频{label}{bv}已由插件自动下载并发送]"

    @staticmethod
    def _message_prompt_pairs(event, req):
        pairs = []
        prompts = getattr(req, "user_prompt", None) or []
        prompt_idx = 0
        for msg in getattr(event, "messages", None) or []:
            while prompt_idx < len(prompts) and not (
                    getattr(prompts[prompt_idx], "name", None) == "message"
                    and getattr(prompts[prompt_idx], "source", None) == "system"):
                prompt_idx += 1
            if prompt_idx >= len(prompts):
                break
            pairs.append((msg, prompts[prompt_idx]))
            prompt_idx += 1
        return pairs

    @on.llm_request(priority=Priority.LOW - 5)
    async def _inject_auto_sent_note(self, event: KiraMessageBatchEvent, req: LLMRequest, *_):
        if not self.enabled: return
        sid = getattr(event.session, "sid", None)
        if not sid: return
        recs = self._auto_sent.get(sid)
        if not recs: return
        if isinstance(recs, dict):
            recs = [recs]
            self._auto_sent[sid] = recs
        now = time.time()
        recs = [r for r in recs
                if isinstance(r, dict) and now - float(r.get("ts") or 0) <= 300]
        if not recs:
            self._auto_sent.pop(sid, None)
            return
        self._auto_sent[sid] = recs
        pairs = self._message_prompt_pairs(event, req)
        if not pairs:
            return
        consumed = set()
        for rec in recs:
            note = self._auto_sent_note(rec)
            if not note:
                continue
            keys = [k for k in (rec.get("match_keys") or []) if k]
            bvid = str(rec.get("bvid") or "")
            if bvid and bvid not in keys:
                keys.append(bvid)
            want_mid = str(rec.get("message_id") or "")
            cross_turn = bool(rec.get("attempted"))
            hit = False
            for msg, p in pairs:
                if not isinstance(getattr(p, "content", None), str):
                    continue
                if want_mid and want_mid == self._msg_id(msg):
                    hit = True
                elif not cross_turn:
                    # 优先用框架已渲染好的 message_str（不含 base64），没有再回落截断收集
                    msg_text = getattr(msg, "message_str", None) or ""
                    if not msg_text:
                        msg_text = _collect_chain_text(getattr(msg, "chain", None))
                    hit = any(k in msg_text for k in keys)
                if hit:
                    if note not in p.content:
                        p.content = (p.content or "") + note
                    logger.info("[VC] 已在上下文里标注「自动发送视频」: %s",
                                bvid or (keys[0] if keys else "?"))
                    if (rec.get("state") or "") != "pending":
                        consumed.add(rec.get("rid"))
                    else:
                        rec["injected"] = True
                    rec["attempted"] = True   # 同轮机会已用，跨轮只按 message_id
                    break
            if not hit:
                # 本轮没匹配到不丢记录（跨轮只按 message_id 精确匹配，TTL 兜底）
                rec["attempted"] = True
        if consumed:
            kept = [r for r in recs
                    if not (r.get("rid") in consumed and (r.get("state") or "") != "pending")]
            if kept:
                self._auto_sent[sid] = kept
            else:
                self._auto_sent.pop(sid, None)

    # ── 入口 E：用户引用已发送视频时的说明（在当轮消息末尾补，不唤醒新回合） ──
    @staticmethod
    def _quoted_kind_ok(ent: dict, reply) -> bool:
        rc = getattr(reply, "chain", None)
        if not rc:
            return True
        kinds = set()
        try:
            for ele in rc:
                name = type(ele).__name__
                if name == "Video":
                    kinds.add("video")
                elif name == "Record":
                    kinds.add("voice")
        except Exception:
            return True
        if not kinds:
            return True
        return str(ent.get("kind") or "") in kinds

    def _quoted_entry(self, sid: str, reply):
        led = self._ledger
        if led is None:
            return None
        mid = str(getattr(reply, "message_id", "") or "")
        adapter_prefix = str(sid or "").split(":", 1)[0]
        ent = led.lookup(sid, mid, adapter_prefix=adapter_prefix) if mid else None
        if ent is not None:
            return ent
        rc = getattr(reply, "chain", None)
        if not rc:
            return None
        bvid = ""
        name = ""
        try:
            for ele in rc:
                if type(ele).__name__ not in ("Video", "Record"):
                    continue
                for key in ("name", "file"):
                    v = getattr(ele, key, None)
                    if not isinstance(v, str) or not v or len(v) > 512:
                        continue
                    if v.startswith("data:") or v.startswith("base64://"):
                        continue
                    m = BVID_RE.search(v)
                    if m and not bvid:
                        bvid = m.group(0)
                    if key == "name" and not name:
                        name = v
        except Exception:
            pass
        if bvid or name:
            return led.lookup(sid, "", adapter_prefix=adapter_prefix, bvid=bvid, name=name)
        return None

    @staticmethod
    def _quote_note(ent: dict) -> str:
        title = str(ent.get("title") or "")
        bvid = str(ent.get("bvid") or "")
        label = f"《{title}》" if title else ""
        if bvid:
            return (f"[系统提示：被引用的视频{label}（{bvid}）"
                    "是插件此前根据 B站链接自动下载并发送的]")
        name = str(ent.get("name") or "")
        return f"[系统提示：被引用的视频{label or name}是插件此前自动发送的本地视频]"

    @on.llm_request(priority=Priority.LOW - 5)
    async def _inject_quoted_note(self, event: KiraMessageBatchEvent, req: LLMRequest, *_):
        if not self.enabled:
            return
        if self._ledger is None:
            return
        sid = getattr(event.session, "sid", None) or ""
        if not sid:
            return
        try:
            pairs = self._message_prompt_pairs(event, req)
        except Exception:
            return
        for msg, p in pairs:
            if not isinstance(getattr(p, "content", None), str):
                continue
            try:
                chain = list(getattr(msg, "chain", None) or [])
            except Exception:
                continue
            for ele in chain:
                if type(ele).__name__ != "Reply":
                    continue
                try:
                    ent = self._quoted_entry(sid, ele)
                    if ent is None or not self._quoted_kind_ok(ent, ele):
                        continue
                    note = self._quote_note(ent)
                except Exception:
                    continue
                if not note:
                    continue
                target = p
                mid = str(getattr(ele, "message_id", "") or "")
                if mid and f"[Reply ID: {mid}" not in p.content:
                    for _, pp in pairs:
                        if isinstance(getattr(pp, "content", None), str) and \
                                f"[Reply ID: {mid}" in pp.content:
                            target = pp
                            break
                if note in (target.content or ""):
                    continue
                target.content = (target.content or "") + "\n" + note

    # ── 改写消息里的视频占位（让 bot 拿到可用的路径，而不是"没缓存"） ──

    _VIDEO_PLACEHOLDER_RE = re.compile(
        r"\[Video name:\s*([^\]\(]+?)\s*\(Video size over 10MB, not cached\)\]")

    def _rewrite_video_notes(self, event, req, sid: str) -> None:
        """把框架渲染的 `[Video name: X (Video size over 10MB, not cached)]`
        替换成我们能提供的最佳信息：

          - 已缓存     → [视频已缓存: <相对路径>]
          - 缓存失败   → [视频未缓存: <原因>]
          - 还没结果   → [视频 X（可用 analyze_video 分析）]（中性文案，不会过期）

        最后一种很关键：即使因为缓存策略没提前下，也要让 bot 知道
        「工具其实能处理」，而不是像以前那样回答"我看不到内容"。
        """
        cached = self._cached_videos.get(sid) or []
        failed = self._video_failures.get(sid) or {}
        if not cached and not failed and sid not in self._pending:
            return
        repl = {}
        for c in cached:
            n = str(c.get("orig_name") or "").strip().lower()
            if n:
                repl[n] = f"[视频已缓存: {c.get('rel','')}]"
        for n, reason in failed.items():
            repl.setdefault(n.lower(), f"[视频未缓存: {reason}]")

        prompt_idx = 0
        for msg in (getattr(event, "messages", None) or []):
            while prompt_idx < len(req.user_prompt) and not (
                    req.user_prompt[prompt_idx].name == "message"
                    and req.user_prompt[prompt_idx].source == "system"):
                prompt_idx += 1
            if prompt_idx >= len(req.user_prompt):
                break
            p = req.user_prompt[prompt_idx]; prompt_idx += 1
            if not isinstance(p.content, str) or "[Video name:" not in p.content:
                continue

            def _sub(m, _repl=repl):
                name = (m.group(1) or "").strip()
                hit = _repl.get(name.lower())
                if hit:
                    return hit
                return f"[视频 {name}（可用 analyze_video 分析）]"

            p.content = self._VIDEO_PLACEHOLDER_RE.sub(_sub, p.content)

    # 纯音频扩展名（判断 local_path 是音频还是视频，避免把 mp3 当视频去抽帧）
    _AUDIO_EXT_RE = re.compile(
        r"\.(mp3|wav|m4a|aac|ogg|oga|opus|flac|amr|weba)$", re.I)

    def _rewrite_audio_notes(self, event, req, sid: str) -> None:
        """把框架渲染的音频占位补上我们缓存的本地路径。

        框架对音频只做一次 STT 然后把文字塞进占位符（没配 STT 时甚至是
        `[Speech recognition unavailable]`）：
          - `[Record <转写>]`：文件本身完全不给模型
          - `[File name: x, file_path: …]`：路径是框架 temp 里的副本（会被清理），
            且超过 10MB 时只有一行占位
        这里在原文前追加我们自己的持久缓存路径，不删原文（保留框架已有的转写）。

        没缓存过就不改（保持原样）。路径按「来源身份」登记，所以按列表顺序
        逐个对应，不按文件名猜。
        """
        cached = self._cached_audios.get(sid) or []
        if not cached:
            return
        notes = [f"[音频已缓存: {c.get('rel','')}]" for c in cached]

        prompt_idx = 0
        for msg in (getattr(event, "messages", None) or []):
            while prompt_idx < len(req.user_prompt) and not (
                    req.user_prompt[prompt_idx].name == "message"
                    and req.user_prompt[prompt_idx].source == "system"):
                prompt_idx += 1
            if prompt_idx >= len(req.user_prompt):
                break
            p = req.user_prompt[prompt_idx]; prompt_idx += 1
            if not isinstance(p.content, str):
                continue
            if "[Record" not in p.content and "[File name:" not in p.content:
                continue
            for note in notes:
                if note in p.content:
                    continue
                if "[Record" in p.content:
                    p.content = p.content.replace("[Record", note + " [Record", 1)
                else:
                    p.content = p.content.replace("[File name:", note + " [File name:", 1)
                notes.remove(note)
                break

    # ── Prompt ──

    @on.llm_request(priority=Priority.LOW - 5)
    async def _inject(self, event, req: LLMRequest, *_):
        if not self.enabled: return
        sid = self._sid(event)
        if not sid: return
        has_pending = sid in self._pending
        cached_list = self._cached_videos.get(sid) or []
        # pending 有时效：超过 10 分钟没被用掉就不再提示（避免每轮都刷）
        if has_pending:
            if time.time() - self._pending[sid].get("ts", 0) > 600:
                self._pending.pop(sid, None)
                has_pending = False
        # ① 先把消息里框架写的「(Video size over 10MB, not cached)」改写成可用信息
        #    （每条 prompt 都是当轮新渲染的，所以每轮都要改；改写内容会随消息进历史）
        try:
            self._rewrite_video_notes(event, req, sid)
        except Exception as e:
            logger.debug("[VC] 改写视频占位失败: %s", e)
        # ①-b 纯音频：框架只给转写文本，这里补上本地路径（供能听音频的模型组分析）
        try:
            self._rewrite_audio_notes(event, req, sid)
        except Exception as e:
            logger.debug("[VC] 改写音频占位失败: %s", e)

        cached_audio = self._cached_audios.get(sid) or []
        if (not has_pending and not cached_list and not cached_audio
                and not self._sid_sessions.get(sid)
                and not self._video_failures.get(sid)):
            return
        hint = ""
        if cached_list:
            # 已缓存 → 给「怎么用」的提示；放在当前 user 尾部，避免改变系统缓存前缀。
            first = cached_list[-1]
            hint = (f"\n【视频】已缓存的视频用 analyze_video(local_path=\"{first.get('rel','')}\") "
                    f"分析内容（画面 + 语音转写一起）")
        elif cached_audio and self.audio_enabled_basic:
            first = cached_audio[-1]
            hint = (f"\n【音频】已缓存的音频用 analyze_video(local_path=\"{first.get('rel','')}\") "
                    f"分析内容（纯音频会交给能听音频的模型组）")
        elif self.video_analysis_enabled and has_pending:
            url = self._pending[sid].get("url", "")
            if BILI_RE.search(url):
                hint = "\n【B站视频】analyze_video / send_video / search_bili_video"
            else:
                hint = "\n【视频】analyze_video 分析内容"
        if hint and not any(getattr(p, "name", "") == "video_comprehension"
                            for p in req.user_prompt):
            # 动态路径不能写进 system_prompt：否则每来一个新视频都会使系统
            # 前缀与其后的历史缓存失效。persist=False 保证提示也不污染历史。
            req.user_prompt.append(Prompt(
                hint, name="video_comprehension", source="system", persist=False))

    # ── 视频检测 ──

    @staticmethod
    def _is_video_ele(ele) -> bool:
        """判断是否为视频元素（真实类名是 Video；兼容子类与包装类）"""
        n = type(ele).__name__
        if n == "Video" or n.endswith("Video"):
            return True
        t = getattr(ele, "type", None)
        return str(getattr(t, "name", t) or "").lower() == "video" and hasattr(ele, "file")

    def _iter_videos(self, chain, depth: int = 0):
        """递归遍历消息链找 Video 元素。

        ⚠️ 只扫顶层是不够的，视频可能藏在：
          - `Reply.chain`（引用消息，单数 MessageChain）
          - `Forward.chains`（合并转发，复数 list[MessageChain]）
        框架对这类视频常因拿不到 file_size 而放弃缓存，所以这里必须递归接管。
        """
        if depth > 4:
            return
        for ele in chain or []:
            try:
                if self._is_video_ele(ele):
                    yield ele
                # 引用消息：单条内层链
                inner = getattr(ele, "chain", None)
                if inner:
                    yield from self._iter_videos(inner, depth + 1)
                # 合并转发：内层链列表
                for c in (getattr(ele, "chains", None) or []):
                    yield from self._iter_videos(c, depth + 1)
            except Exception:
                continue

    @staticmethod
    def _is_audio_ele(ele) -> bool:
        """判断是否为纯音频元素。

        两种来源都要认：
          - Record：QQ/TG 的语音、音乐（常是 base64）
          - File：用户直接发的 mp3/wav/flac 等文件（QQ 群文件/私聊文件、
            Telegram 文档都会变成 File，file 字段是 URL 或路径）
        与视频同一风格：先认真实类名，再兼容包装类（type=record/file）。
        文件要按扩展名/MIME 判断，普通的 pdf/zip 不能被当成音频。
        """
        n = type(ele).__name__
        t = getattr(ele, "type", None)
        tname = str(getattr(t, "name", t) or "").lower()
        if n == "Record" or n.endswith("Record") or tname == "record":
            return hasattr(ele, "file")
        if n == "File" or tname == "file":
            if not hasattr(ele, "file"):
                return False
            mime = str(getattr(ele, "mime", "") or "").lower()
            if mime.startswith("audio/"):
                return True
            name = str(getattr(ele, "name", "") or "") or str(getattr(ele, "file", "") or "")
            return bool(VideoComprehensionPlugin._AUDIO_EXT_RE.search(name))
        return False

    def _iter_audios(self, chain, depth: int = 0):
        """递归遍历消息链找纯音频元素（引用 chain / 合并转发 chains 同样要扫）。"""
        if depth > 4:
            return
        for ele in chain or []:
            try:
                if self._is_audio_ele(ele):
                    yield ele
                inner = getattr(ele, "chain", None)
                if inner:
                    yield from self._iter_audios(inner, depth + 1)
                for c in (getattr(ele, "chains", None) or []):
                    yield from self._iter_audios(c, depth + 1)
            except Exception:
                continue

    @staticmethod
    def _reply_message_ids(chain) -> list:
        """取出「内层链为空」的引用元素 ID。

        内层链有内容说明适配器已完整解析过，本地找过没有就是真没有；
        只有链为空（没解析出来）才值得按 ID 主动拉一次，避免白调接口。
        """
        ids = []
        for ele in chain or []:
            try:
                if type(ele).__name__ == "Reply":
                    if getattr(ele, "chain", None):
                        continue
                    mid = getattr(ele, "message_id", None)
                    if mid:
                        ids.append(str(mid))
            except Exception:
                continue
        return ids

    @staticmethod
    def _cache_identity(source_url: str) -> str:
        # 只保存哈希，不把可能带签名参数的 URL 写进文件名。
        return hashlib.sha256(str(source_url).encode("utf-8")).hexdigest()[:16]

    def _find_cached(self, safe_name: str, source_url: str = "", identity: str = "") -> str:
        """只按来源身份复用，绝不因文件名相同就错配不同视频/音频。

        identity 可直接给出（base64 音频没有 URL，用内容哈希当身份）。
        """
        ident = identity or (self._cache_identity(source_url) if source_url else "")
        if not ident:
            return ""
        p = os.path.join(self.other_cache_dir, f"v{ident}_{safe_name}")
        try:
            if os.path.isfile(p) and os.path.getsize(p) > 0:
                return p
        except OSError:
            pass
        return ""

    def _remember_cached(self, sid: str, safe_name: str, path: str, source_url: str = "",
                         audio: bool = False):
        """登记到该会话的已缓存列表（列表结构，支持一条消息里多个视频/音频）

        audio=True 时登记进音频列表：两者分开记，视频的占位改写不会被音频污染，
        音频也不会被当成"可抽帧的视频"。
        """
        try:
            rel = os.path.relpath(path, get_data_path()).replace("\\", "/")
        except Exception:
            rel = path
        try:
            size_mb = os.path.getsize(path) / (1024 * 1024)
        except Exception:
            size_mb = 0.0
        if not audio:
            failures = self._video_failures.get(sid)
            if failures is not None:
                failures.pop(safe_name, None)
                if not failures:
                    self._video_failures.pop(sid, None)
                    self._video_failure_times.pop(sid, None)
        store = self._cached_audios if audio else self._cached_videos
        lst = store.setdefault(sid, [])
        for c in lst:
            if c.get("path") == path:
                c["ts"] = time.time()
                if source_url:
                    c["source_url"] = source_url
                return
        lst.append({"orig_name": safe_name, "path": path, "rel": rel,
                    "size_mb": size_mb, "ts": time.time(), "source_url": source_url})

    @staticmethod
    def _explain_failure(e: Exception) -> str:
        msg = str(e)
        if "超过上限" in msg or type(e).__name__ == "DownloadTooLarge":
            return "超过单文件大小上限"
        return f"下载失败（{type(e).__name__}）"

    async def _cache_incoming_media(self, sid: str, url: str, name: str = "",
                                    audio: bool = False) -> str:
        """把收到的媒体（视频 / 纯音频）下载到本地缓存目录，供 bot 直接使用。

        框架在 file_size 缺失时不会缓存视频（且文案会误导成"超过 10MB"）；
        纯音频则只会被 STT 成文字。这里自己下下来并记住路径，下一轮对话告诉 bot。

        audio=True 走音频分支：扩展名白名单、音频上限、登记到音频列表；
        其余逻辑（按来源身份复用、并发去重、失败记录）与视频完全一致。
        """
        try:
            os.makedirs(self.other_cache_dir, exist_ok=True)
            if audio:
                safe = re.sub(r"[^\w.\-]+", "_", (name or "").strip()) or "audio.mp3"
                if not re.search(r"\.(mp3|wav|m4a|aac|ogg|oga|opus|flac|amr|webm|weba)$", safe, re.I):
                    safe += ".mp3"
                max_mb = self.max_audio_mb
            else:
                safe = re.sub(r"[^\w.\-]+", "_", (name or "").strip()) or "video.mp4"
                if not re.search(r"\.(mp4|mov|mkv|webm|avi|flv|m4v|ts|wmv)$", safe, re.I):
                    safe += ".mp4"
                max_mb = self.cache_max_file_mb
            identity = self._cache_identity(url)
            async with self._session_lock(f"incoming:{identity}"):
                existing = self._find_cached(safe, url, identity=identity)
                if existing:
                    self._remember_cached(sid, safe, existing, url, audio=audio)
                    logger.info("[VC] %s已在缓存中，按来源复用: %s",
                                "音频" if audio else "视频", os.path.basename(existing))
                    return existing
                path = os.path.join(self.other_cache_dir, f"v{identity}_{safe}")
                max_bytes = int(max_mb * 1024 * 1024) if max_mb > 0 else 0
                try:
                    await download_video(url, path, timeout=self.dl_timeout, max_bytes=max_bytes)
                except Exception as de:
                    if not audio:
                        self._video_failures.setdefault(sid, {})[safe] = self._explain_failure(de)
                        self._video_failure_times[sid] = time.time()
                    raise
                if os.path.exists(path) and os.path.getsize(path) > 0:
                    self._remember_cached(sid, safe, path, url, audio=audio)
                    store = self._cached_audios if audio else self._cached_videos
                    logger.info("[VC] %s已缓存(%d): %s (%.2fMB)",
                                "音频" if audio else "视频", len(store.get(sid) or []),
                                os.path.basename(path), os.path.getsize(path) / (1024 * 1024))
                    return path
                logger.warning("[VC] %s缓存后文件为空: %s", "音频" if audio else "视频", url)
        except Exception as e:
            logger.warning("[VC] %s缓存失败: %s", "音频" if audio else "视频", e)
        return ""

    async def _cache_incoming_video(self, sid: str, url: str, name: str = "") -> str:
        """视频入口（保持既有签名与行为不变）。"""
        return await self._cache_incoming_media(sid, url, name, audio=False)

    async def _cache_incoming_audio(self, sid: str, url: str, name: str = "") -> str:
        """纯音频入口：下载并登记到音频缓存列表。"""
        return await self._cache_incoming_media(sid, url, name, audio=True)

    async def _cache_inline_audio(self, sid: str, b64: str, mime: str = "",
                                  name: str = "") -> str:
        """把内联音频（QQ 的 Record 是 base64）落盘并登记。

        与 _cache_incoming_media 共用同一套身份/去重/登记逻辑，
        但身份是**内容哈希**（内联数据没有 URL），同样并发只写一次。

        性能：base64 解码与写盘都在线程里（大语音可达数 MB，不能卡事件循环）；
        超过音频大小上限直接放弃（与 URL 来源同一条限制，防止把磁盘写满）。
        """
        import base64 as _b64

        payload = str(b64 or "")
        # 兼容适配器可能带的包装形式：base64://xxx、data:audio/...;base64,xxx
        if payload.startswith("base64://"):
            payload = payload[len("base64://"):]
        if payload.startswith("data:") and ";base64," in payload:
            header, _, payload = payload.partition(",")
            if not mime and ":" in header:
                mime = header[5:].split(";", 1)[0]
        payload = payload.strip()

        def _decode() -> bytes:
            try:
                return _b64.b64decode(payload)
            except Exception:
                return b""

        raw = await asyncio.to_thread(_decode)
        if not raw:
            return ""
        max_mb = self.max_audio_mb
        if max_mb > 0 and len(raw) > max_mb * 1024 * 1024:
            logger.warning("[VC] 内联音频 %.1fMB 超过上限 %dMB，跳过缓存",
                           len(raw) / (1024 * 1024), max_mb)
            return ""
        try:
            os.makedirs(self.other_cache_dir, exist_ok=True)
            ext = ".mp3"
            for e, m in ((".mp3", "mpeg"), (".wav", "wav"), (".m4a", "mp4"),
                         (".ogg", "ogg"), (".opus", "opus"), (".flac", "flac"),
                         (".amr", "amr"), (".webm", "webm")):
                if mime and m in mime.lower():
                    ext = e
                    break
            else:
                # mime 缺失（QQ 常常不给）：按文件头猜，避免把 wav 存成 .mp3
                ext = _sniff_audio_ext(raw)
            safe = re.sub(r"[^\w.\-]+", "_", (name or "").strip()) or f"audio{ext}"
            if os.path.splitext(safe)[1].lower() not in _AUDIO_SUFFIXES:
                # 名字没有音频扩展名（或与真实格式不符）→ 以内容为准补上
                safe = (os.path.splitext(safe)[0] or "audio") + ext
            identity = hashlib.sha256(raw).hexdigest()[:16]
            async with self._session_lock(f"incoming:{identity}"):
                path = self._find_cached(safe, identity=identity)
                if not path:
                    path = os.path.join(self.other_cache_dir, f"v{identity}_{safe}")
                    tmp = f"{path}.part.{os.getpid()}"
                    try:
                        await asyncio.to_thread(_write_bytes, tmp, raw)
                        await asyncio.to_thread(os.replace, tmp, path)
                    except BaseException:
                        # 写一半失败：只删自己的临时文件，绝不动已有缓存
                        try:
                            os.remove(tmp)
                        except OSError:
                            pass
                        raise
                self._remember_cached(sid, safe, path, identity, audio=True)
                logger.info("[VC] 内联音频已落盘: %s (%.2fMB)",
                            os.path.basename(path), len(raw) / (1024 * 1024))
                return path
        except Exception as e:
            logger.warning("[VC] 内联音频落盘失败: %s", e)
        return ""

    def _any_group_needs_stt(self) -> bool:
        """是否还有模型组需要 ASR 转写（即：不是所有启用的组都自带音视频理解）"""
        if not self._profiles:
            return True
        return any(not p.native_audio for p in self._profiles)

    async def _cache_then_transcribe(self, sid: str, url: str, name: str = ""):
        """缓存视频后立刻并行启动转写（这样 bot 真要分析时通常已算好）

        若当前启用的模型组**全部**自带音视频理解（不需要 STT），就不再跑 ASR。

        ⚠️ 统一挂在「后台任务闸」下（S2）：原先裸 create_task，群里连发多个视频
        会同时开多路下载 + 多路 ffmpeg + 多路 ASR 切片，把 CPU/带宽打满。
        """
        async with self._bg_gate():
            path = await self._cache_incoming_video(sid, url, name)
            if path:
                task = await self._start_transcript_task(
                    path, skip_asr=not self._any_group_needs_stt())
                if task is not None:
                    try:
                        # 闸必须覆盖转写生命周期，而不是创建 Task 后就释放。
                        # shield 防止重复缓存请求的取消误伤共享的同一转写任务。
                        await asyncio.shield(task)
                    except Exception as e:
                        logger.debug("[VC] 后台转写结束（已降级不影响分析）: %s", e)

    def _bg_gate(self):
        """后台重活的统一并发闸（缓存 / 转写）。

        与分析任务的闸分开：这两类是被动触发的（收到视频就缓存），
        不能让它们把「分析任务的槽」占满，否则用户主动发起的分析会排队。
        上限取 max(2, 每会话并发数)，避免连发视频时同时开太多路。
        """
        if self._bg_sem is None or self._bg_sem_limit != self._bg_limit():
            self._bg_sem = asyncio.Semaphore(self._bg_limit())
            self._bg_sem_limit = self._bg_limit()
        return self._bg_sem

    def _bg_limit(self) -> int:
        return max(2, min(16, self.max_parallel_per_chat * 2))

    # ── 语音转写（把"声音"变成模型读得到的文字） ──

    def _asr_ready(self) -> bool:
        return bool(self.audio_enabled and self.audio_base_url and self.audio_model)

    def _transcript_key(self, video_path: str) -> str:
        try:
            st = os.stat(video_path)
            raw = f"{os.path.abspath(video_path)}:{st.st_size}:{st.st_mtime_ns}"
        except Exception:
            raw = str(video_path)
        return hashlib.md5(raw.encode()).hexdigest()[:16]

    def _legacy_transcript_key(self, video_path: str) -> str:
        """1.18.0 初版使用的秒级键，仅用于读取并迁移旧缓存。"""
        try:
            st = os.stat(video_path)
            raw = f"{os.path.abspath(video_path)}:{st.st_size}:{int(st.st_mtime)}"
        except Exception:
            raw = str(video_path)
        return hashlib.md5(raw.encode()).hexdigest()[:16]

    async def _load_video_transcript(self, video_path: str, key: str):
        """优先纳秒键；兼容旧秒级缓存，命中后迁移而非重跑 ASR。"""
        data = await self._load_transcript(key)
        if data:
            return data
        legacy = self._legacy_transcript_key(video_path)
        if legacy == key:
            return None
        data = await self._load_transcript(legacy)
        if data:
            await self._save_transcript(key, data)
        return data

    def _transcript_path(self, key: str) -> str:
        d = os.path.join(self.other_cache_dir, ".transcripts")
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, f"{key}.json")

    @staticmethod
    def _read_json_file(path: str):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _write_json_file(path: str, data: dict) -> None:
        """原子写（唯一临时文件 + os.replace）：并发读不会读到半截 JSON。"""
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        tmp = f"{path}.tmp.{os.getpid()}.{time.time_ns()}"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    async def _load_transcript(self, key: str):
        """读转写缓存（磁盘 I/O 放线程，不阻塞事件循环）。"""
        try:
            p = self._transcript_path(key)
            if os.path.isfile(p):
                return await asyncio.to_thread(self._read_json_file, p)
        except Exception:
            pass
        return None

    async def _save_transcript(self, key: str, data: dict):
        """写转写缓存（磁盘 I/O 放线程，不阻塞事件循环）。"""
        try:
            await asyncio.to_thread(self._write_json_file, self._transcript_path(key), data)
        except Exception as e:
            logger.debug("[VC] 转写缓存写入失败: %s", e)

    async def _segment_transcribe(self, wav: str, speech_ranges, work: str):
        """兜底：ASR 不返回时间戳时，用本地 VAD 切块逐块识别来造时间轴。

        只在「服务只给纯文本」时才会走到这里（例如硅基流动 SenseVoice）。
        """
        blocks = merge_ranges(speech_ranges, gap=self.audio_gap_sec,
                              max_len=self.audio_block_sec,
                              max_count=self.audio_max_blocks)
        if not blocks:
            return []
        sem = asyncio.Semaphore(self.audio_concurrency)

        async def _one(i: int, s: float, e: float):
            async with sem:
                try:
                    seg_path = os.path.join(work, f"blk_{i:03d}.wav")
                    await slice_audio(wav, seg_path, s, e)
                    r = await asr_transcribe(seg_path, self.audio_base_url,
                                             self.audio_api_key, self.audio_model,
                                             timeout=self.audio_timeout,
                                             language=self.audio_language,
                                             use_proxy=self.audio_use_proxy,
                                             extra_headers=self.audio_extra_headers,
                                             extra_body=self.audio_extra_body)
                    txt = (r.get("text") or "").strip()
                    return {"start": s, "end": e, "text": txt} if txt else None
                except Exception as ex:
                    logger.debug("[VC] 切块转写失败 [%.1f-%.1f]: %s", s, e, ex)
                    return None

        results = await asyncio.gather(*(_one(i, s, e) for i, (s, e) in enumerate(blocks)))
        logger.info("[VC] 切块转写：%d 块 → %d 段有文字（ASR 无原生时间戳）",
                    len(blocks), sum(1 for x in results if x))
        return [x for x in results if x]

    def _bili_transcript_key(self, bvid: str, cid: int) -> str:
        """B站转写缓存键：按 bvid+cid（跨清晰度/文件格式稳定，可被预取复用）。"""
        return hashlib.md5(f"bili:{bvid}:{cid}".encode("utf-8")).hexdigest()[:16]

    def _transcript_key_for(self, video_path: str, bvid: str = "", cid: int = 0) -> str:
        if bvid and cid:
            return self._bili_transcript_key(bvid, cid)
        return self._transcript_key(video_path)

    @staticmethod
    def _chunk_cut_points(speech_ranges, total: float, n: int) -> list:
        """在静音段中点附近选切点（±8s 内最近者），否则按等分。"""
        silences = []
        cursor = 0.0
        for r in (speech_ranges or []):
            try:
                s, e = float(r[0]), float(r[1])
            except Exception:
                continue
            if s > cursor + 0.05:
                silences.append((cursor, s))
            cursor = max(cursor, e)
        if total > cursor + 0.05:
            silences.append((cursor, total))
        cuts = []
        for k in range(1, max(2, int(n))):
            target = total * k / n
            best = None
            for s, e in silences:
                mid = (s + e) / 2.0
                if abs(mid - target) <= 8 and (best is None or abs(mid - target) < abs(best - target)):
                    best = mid
            cuts.append(float(best if best is not None else target))
        out = []
        last = 0.0
        for c in cuts:
            c = max(c, last + 1.0)
            if c < total - 0.5:
                out.append(round(c, 3))
                last = c
        return out

    async def _transcribe_chunked(self, wav: str, total: float, speech_ranges, work: str):
        """长音频分段并发转写：按静音切点切块 → 并发 ASR → 时间戳加偏移合并。

        任一块失败返回 None（调用方回退整段单次识别，保证不丢结果）。
        """
        try:
            sec = float(self.audio_chunk_sec or 0)
        except (TypeError, ValueError):
            sec = 60.0
        # 分块数按目标块长算（最多 64 块）；并发由信号量按 audio_concurrency 限流
        n = max(2, min(64, int(math.ceil(total / max(15.0, sec)))))
        cuts = self._chunk_cut_points(speech_ranges, total, n)
        bounds = []
        prev = 0.0
        for c in cuts:
            bounds.append((prev, c))
            prev = c
        bounds.append((prev, total))
        sem = asyncio.Semaphore(max(1, int(self.audio_concurrency or 1)))

        async def _one(i: int, s: float, e: float):
            async with sem:
                p = os.path.join(work, f"chk_{i:02d}.wav")
                await slice_audio_precise(wav, p, s, e)
                r = await asr_transcribe(p, self.audio_base_url, self.audio_api_key,
                                         self.audio_model, timeout=self.audio_timeout,
                                         language=self.audio_language,
                                         use_proxy=self.audio_use_proxy,
                                         extra_headers=self.audio_extra_headers,
                                         extra_body=self.audio_extra_body)
                segs = r.get("segments") or []
                if segs:
                    out = []
                    for g in segs:
                        try:
                            st = s + float(g.get("start") or 0)
                            en = s + float(g.get("end") or 0)
                        except (TypeError, ValueError):
                            continue
                        tx = str(g.get("text") or "").strip()
                        if tx:
                            out.append({"start": round(st, 3), "end": round(en, 3), "text": tx})
                    return out
                txt = (r.get("text") or "").strip()
                return [{"start": round(s, 3), "end": round(e, 3), "text": txt}] if txt else []

        tasks = [asyncio.ensure_future(_one(i, s, e)) for i, (s, e) in enumerate(bounds)]
        try:
            parts = await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        except Exception as ex:
            for t in tasks:                        # 一块失败 → 取消其余，避免残留写入
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            logger.info("[VC] 分段转写失败，回退整段识别: %s", ex)
            return None
        segs = [x for part in parts for x in part]
        segs.sort(key=lambda x: float(x.get("start") or 0))
        logger.info("[VC] 分段转写完成：%d 块并发 → %d 段", len(bounds), len(segs))
        return segs

    async def _build_transcript(self, video_path: str, bvid: str = "", cid: int = 0,
                                skip_asr: bool = False, cache_key: str = "",
                                try_subtitle: bool = True) -> dict:
        """完整转写流程。

        ① B 站视频优先用**官方字幕**（精确时间轴、免费、不用抽音轨）
        ② 没有字幕再走 ASR：抽音轨 → 静音分析 → 转写（长音频分段并发）→ (必要时切块补轴)
        """
        want_sub = bool(try_subtitle and self.bili_use_subtitle and bvid and cid)
        if not self.audio_enabled or (not want_sub and not self._asr_ready()):
            return {}
        key = cache_key or self._transcript_key_for(video_path, bvid, cid)
        if bvid and cid:
            cached = await self._load_transcript(key)
        else:
            cached = await self._load_video_transcript(video_path, key)
        if cached:
            return cached
        t0 = time.time()

        # ① B 站官方字幕优先
        if want_sub:
            try:
                segs, lan_doc, n_tracks = await get_bilibili_subtitle(
                    bvid, cid, self.bili_cookie, prefer_lan=self.audio_language,
                    timeout=self.dl_timeout)
                if segs:
                    doc = build_timeline_doc(
                        segs, [], 0,
                        header=(f"【视频字幕（B站 {lan_doc or 'CC'}，共{n_tracks}条轨）"
                                f"· 时间轴与画面帧口径一致】"))
                    data = {"doc": doc, "segments": segs, "speech": [],
                            "total": round(float(segs[-1].get("end") or 0), 3),
                            "native_axis": True, "asr_source": "bilibili_subtitle",
                            "elapsed": round(time.time() - t0, 2)}
                    await self._save_transcript(key, data)
                    logger.info("[VC] 用上 B 站官方字幕：%d 条（%s，用时 %.1fs）",
                                len(segs), lan_doc or "?", time.time() - t0)
                    return data
                logger.info("[VC] 该 B 站视频无可用字幕，转音频识别")
            except Exception as e:
                logger.info("[VC] B 站字幕获取失败，转音频识别: %s", e)
        # ② 音频识别（自带音视频理解的模型不需要）
        if skip_asr:
            logger.info("[VC] 该模型组自带音视频理解，跳过语音识别")
            return {}
        if not self._asr_ready():
            return {}
        if not video_path or not os.path.isfile(video_path):
            return {}
        work = os.path.join(self.other_cache_dir, f".asr_{key}")
        os.makedirs(work, exist_ok=True)
        try:
            wav = os.path.join(work, "audio.wav")
            await extract_audio(video_path, wav)
            speech, total = await detect_speech_ranges(wav, noise_db=self.audio_silence_db)
            if self.audio_max_sec > 0 and total > self.audio_max_sec:
                logger.info("[VC] 音频 %.0fs 超过转写上限 %.0fs，跳过", total, self.audio_max_sec)
                return {}

            segs = []
            native = False
            source = ""
            # 长音频：分段并发（默认开）——6 分钟音频 33s → ~8s
            chunked = None
            if self.audio_chunk_parallel and self.audio_chunk_sec > 0 \
                    and total >= max(30.0, float(self.audio_chunk_sec) * 2):
                chunked = await self._transcribe_chunked(wav, total, speech, work)
            if chunked is not None:
                # 分段成功（含「全是静音/无文字」→ []）：不再重复整段识别
                segs = normalize_segments_by_duration(chunked, total) if chunked else []
                native = bool(segs)
                source = "chunked"
            else:
                result = await asr_transcribe(wav, self.audio_base_url, self.audio_api_key,
                                              self.audio_model, timeout=self.audio_timeout,
                                              language=self.audio_language,
                                              use_proxy=self.audio_use_proxy,
                                              extra_headers=self.audio_extra_headers,
                                              extra_body=self.audio_extra_body)
                segs = result.get("segments") or []
                native = bool(segs)
                source = result.get("source", "")
                if segs:
                    # 兜底校正：有些服务给毫秒却用秒的字段名
                    segs = normalize_segments_by_duration(segs, total)
                if not segs and (result.get("text") or "").strip() and speech:
                    segs = await self._segment_transcribe(wav, speech, work)
                if result.get("silent") and not segs:
                    logger.info("[VC] 音频识别完成：这段 %.1fs 音频里没有可转写的语音", total)
            # 即使没有语音，也把「有声但无人声」的片段标出来（L2）
            doc = build_timeline_doc(segs, speech, total)
            data = {
                "doc": doc, "segments": segs,
                "speech": [[round(s, 3), round(e, 3)] for s, e in speech],
                "total": round(total, 3),
                "native_axis": native,
                "asr_source": source,
                "elapsed": round(time.time() - t0, 2),
            }
            await self._save_transcript(key, data)
            logger.info("[VC] 语音转写完成：%.1fs，%d 段%s（用时 %.1fs）",
                        total, len(segs), "，原生时间轴" if native else "，本地切块补轴",
                        time.time() - t0)
            return data
        except ASRError as e:
            logger.warning("[VC] 语音转写失败（不影响视频分析）: %s", e)
        except Exception as e:
            logger.warning("[VC] 语音转写异常（不影响视频分析）: %s", e)
        finally:
            # audio.wav / blk_*.wav 只是中间产物；持久结果是 .transcripts/<key>.json。
            # 成功、失败、跳过、取消都尝试清理，Windows 占用导致的残留再由缓存扫描兜底。
            await asyncio.to_thread(shutil.rmtree, work, ignore_errors=True)
        return {}

    async def _start_transcript_task(self, video_path: str, bvid: str = "", cid: int = 0,
                                     skip_asr: bool = False, try_subtitle: bool = True) -> Optional[asyncio.Task]:
        """返回新建或进行中的转写任务；无需转写/已有持久缓存时返回 None。"""
        want_sub = bool(try_subtitle and self.bili_use_subtitle and bvid and cid)
        if not self.audio_enabled or (not want_sub and not self._asr_ready()):
            return None
        if skip_asr and not want_sub:
            return None
        if not video_path or not os.path.isfile(video_path):
            return None
        key = self._transcript_key_for(video_path, bvid, cid)
        if key in self._asr_tasks and not self._asr_tasks[key].done():
            return self._asr_tasks[key]
        cached = (await self._load_transcript(key) if (bvid and cid)
                  else await self._load_video_transcript(video_path, key))
        if cached:
            return None
        # 读缓存是 await（线程池）期间可能有另一个调用也进来了：创建前再查一次，避免重复转写
        if key in self._asr_tasks and not self._asr_tasks[key].done():
            return self._asr_tasks[key]
        task = asyncio.create_task(self._build_transcript(
            video_path, bvid=bvid, cid=cid, skip_asr=skip_asr,
            cache_key=key, try_subtitle=try_subtitle))
        self._asr_tasks[key] = task

        def _cleanup(_t, k=key):
            if self._asr_tasks.get(k) is _t:
                self._asr_tasks.pop(k, None)
        task.add_done_callback(_cleanup)
        return task

    async def _get_transcript(self, video_path: str, wait: float,
                              bvid: str = "", cid: int = 0,
                              skip_asr: bool = False) -> dict:
        """取转写结果：缓存命中→秒用；有进行中任务→最多等 wait 秒；否则现场跑"""
        want_sub = bool(self.bili_use_subtitle and bvid and cid)
        if not self.audio_enabled or (not want_sub and not self._asr_ready()):
            return {}
        if not video_path or not os.path.isfile(video_path):
            return {}
        key = self._transcript_key_for(video_path, bvid, cid)
        cached = (await self._load_transcript(key) if (bvid and cid)
                  else await self._load_video_transcript(video_path, key))
        if cached:
            return cached
        task = self._asr_tasks.get(key)
        if task is None or task.done():
            await self._start_transcript_task(video_path, bvid=bvid, cid=cid, skip_asr=skip_asr)
            task = self._asr_tasks.get(key)
        if task is None:
            return {}
        try:
            return await asyncio.wait_for(asyncio.shield(task), timeout=max(0.1, wait))
        except asyncio.TimeoutError:
            logger.info("[VC] 语音转写未在 %.0fs 内完成，本次分析先不带转写", wait)
            return {}
        except Exception as e:
            logger.warning("[VC] 取转写失败: %s", e)
            return {}

    async def _ensure_bili_audio(self, bvid: str, cid: int) -> str:
        """B站音频流落盘（2.8MB/0.6s），供 ASR 用（不必下整段视频）。"""
        os.makedirs(self.bili_cache_dir, exist_ok=True)
        path = os.path.join(self.bili_cache_dir, f"{bvid}_audio.m4a")
        try:
            if os.path.isfile(path) and os.path.getsize(path) > 0:
                return path
        except OSError:
            pass
        async with self._session_lock(f"bili-audio:{bvid}"):
            try:
                if os.path.isfile(path) and os.path.getsize(path) > 0:
                    return path
            except OSError:
                pass
            await download_bili_audio(bvid, cid, path, cookie=self.bili_cookie,
                                      timeout=self.dl_timeout,
                                      parallel_parts=self.bili_download_parallel_parts)
        return path

    async def _await_transcript_task(self, task, wait: float) -> dict:
        try:
            return await asyncio.wait_for(asyncio.shield(task), timeout=max(0.1, wait))
        except asyncio.TimeoutError:
            logger.info("[VC] 语音转写未在 %.0fs 内完成，本次分析先不带转写", wait)
            return {}
        except Exception as e:
            logger.warning("[VC] 取转写失败: %s", e)
            return {}

    async def _bili_transcript(self, bvid: str, cid: int, skip_asr: bool = False) -> dict:
        """B站转写：字幕优先 → 没有字幕再下音频流（2.8MB）走 ASR。

        缓存键按 bvid+cid，与 `_send_video_by_bvid` 预取的转写共用。
        """
        want_sub = bool(self.bili_use_subtitle and bvid and cid)
        if not self.audio_enabled or (not want_sub and not self._asr_ready()):
            return {}
        key = self._bili_transcript_key(bvid, cid)
        cached = await self._load_transcript(key)
        if cached:
            return cached
        task = self._asr_tasks.get(key)
        if task is not None and not task.done():
            return await self._await_transcript_task(task, self.audio_wait_sec)
        # ① 先试字幕（不需要下载音频）
        if want_sub:
            data = await self._build_transcript("", bvid=bvid, cid=cid,
                                                skip_asr=True, cache_key=key)
            if data:
                return data
        if skip_asr or not self._asr_ready():
            return {}
        # ② 下音频流（2.8MB）→ 走 ASR
        try:
            audio = await self._ensure_bili_audio(bvid, cid)
        except Exception as e:
            logger.info("[VC] B站音频流下载失败（不影响分析）: %s", e)
            return {}
        task = await self._start_transcript_task(audio, bvid=bvid, cid=cid, skip_asr=skip_asr,
                                                 try_subtitle=False)
        if task is None:
            return await self._load_transcript(key) or {}
        return await self._await_transcript_task(task, self.audio_wait_sec)

    async def _transcript_for_session(self, sess, skip_asr: bool = False) -> dict:
        """时间段分析复用首次转写（避免因文件不同而重跑 ASR）。"""
        if sess.bvid and sess.cid:
            return await self._bili_transcript(sess.bvid, sess.cid, skip_asr=skip_asr)
        ref = sess.transcript_ref or sess.compressed_path
        return await self._get_transcript(ref, self.audio_wait_sec, skip_asr=skip_asr)


    @on.im_message(priority=Priority.HIGH)
    async def _detect(self, event: KiraMessageEvent, *_):
        if not self.enabled or not self._ok(event):
            return
        # 插件自己的 notice 不触发缓存/检测
        if getattr(getattr(event, "message", None), "is_notice", False):
            return
        # 防御：bot 自己发的视频（如 send_video 发出去的）不必再当"收到的视频"
        # 缓存/转写一遍 —— 省流量、省 ASR 费用
        if self._is_self_message(event):
            return
        sid = self._sid(event)
        url = None
        vname = ""
        chain_top = getattr(event.message, "chain", None)
        saw_video_ele = False      # 链里出现过 Video（即便 file 为空）
        has_video_seg = False      # raw_message 里有 video 段
        raw_videos = []            # raw/get_msg 里的全部视频 (url, name)

        # 1) 消息链里的 Video 元素（含引用 chain / 合并转发 chains）
        try:
            for ele in self._iter_videos(chain_top):
                saw_video_ele = True
                f = getattr(ele, "file", "") or ""
                if f:
                    url = str(f)
                    vname = str(getattr(ele, "name", "") or "")
                    break
        except Exception:
            pass

        # 2) raw_message（OneBot 原始结构）里找 video 段
        raw = None
        if not url:
            for a in ("raw_message", "source_message", "original_message"):
                v = getattr(event.message, a, None) or getattr(event, a, None)
                if v:
                    if isinstance(v, str):
                        try: raw = json.loads(v)
                        except: continue
                    elif isinstance(v, (dict, list)): raw = v
                    if raw: break
            segs = None
            if isinstance(raw, dict):
                segs = raw.get("message")
            elif isinstance(raw, list):
                segs = raw
            if isinstance(segs, list):
                for s in segs:
                    if isinstance(s, dict) and s.get("type") == "video":
                        has_video_seg = True
                        data = s.get("data") or {}
                        u = data.get("url") or ""
                        if u:
                            raw_videos.append((str(u), str(data.get("name") or "")))
                        if not url:
                            url = u
                            vname = str(data.get("name") or "")

        # 3) 兜底：主动调 OneBot 接口拉（当前消息 → 引用消息）
        #    只在「确实有视频迹象」时才调，避免每条纯文字消息都白跑一次 API
        reply_ids = self._reply_message_ids(chain_top)
        # 主动调 get_msg 是 OneBot 的能力，其他平台只靠消息链/raw_message
        if not url and self._is_onebot(event) and (saw_video_ele or has_video_seg or reply_ids):
            try:
                ad = self.ctx.adapter_mgr.get_adapter(event.adapter.name)
                cl = ad.get_client()

                async def _scan_get_msg(mid) -> list:
                    """取一条消息里的全部视频 (url, name)。"""
                    if not mid:
                        return []
                    rm = await cl.send_action("get_msg", {"id": mid}, timeout=3)
                    found = []
                    if isinstance(rm, dict):
                        for s in (rm.get("message") or []):
                            if isinstance(s, dict) and s.get("type") == "video":
                                data = s.get("data") or {}
                                u = data.get("url") or ""
                                if u:
                                    found.append((str(u), str(data.get("name") or "")))
                    return found

                # 3a) 当前消息
                mid = getattr(event.message, "message_id", None) or getattr(event, "message_id", None)
                try:
                    found = await _scan_get_msg(mid)
                    raw_videos.extend(found)
                    if found:
                        url, vname = found[0]
                except Exception:
                    pass
                # 3b) 引用消息（适配器若没解析出内层链，这里按被引用消息 ID 主动拉）
                if not url:
                    for rid in reply_ids:
                        try:
                            found = await _scan_get_msg(rid)
                            raw_videos.extend(found)
                            if found:
                                url, vname = found[0]
                        except Exception:
                            pass
                        if url:
                            logger.info("[VC] 通过引用消息 ID 主动拉到视频: %s", rid)
                            break
            except Exception:
                pass
        if url:
            self._pending[sid] = {"url": url, "source": "onebot", "ts": time.time()}
            # 缓存策略（cache_scope）：
            #   all       → 每条消息就缓存（旧行为，最耗）
            #   batch     → 等进入 bot 批次后再缓存
            #   mentioned → 只在被 @ / 引用 / 唤醒时才缓存（默认，最省）
            # 注意：URL 始终记录在 _pending，所以 bot 主动调工具时永远有源可用。
            if self.auto_cache_video:
                if self.cache_scope == "all":
                    candidates = []
                    try:
                        for ele in self._iter_videos(chain_top):
                            f = str(getattr(ele, "file", "") or "")
                            if f:
                                candidates.append((f, str(getattr(ele, "name", "") or "")))
                    except Exception:
                        pass
                    candidates.extend(raw_videos)
                    candidates.append((str(url), vname))
                    seen = set()
                    for u, n in candidates:
                        if not u or u in seen:
                            continue
                        seen.add(u)
                        if u.startswith(("http://", "https://")):
                            self._spawn(self._cache_then_transcribe(sid, u, n), name="vc_cache")
                        elif os.path.isfile(u):
                            self._remember_cached(sid, os.path.basename(u), u, u)
                elif os.path.isfile(url):
                    self._remember_cached(sid, os.path.basename(url), url, url)

        # 纯音频（Record/音频文件）：与视频完全同一套 cache_scope 语义
        #   all → 每条消息就缓存；batch/mentioned → 交给 _on_batch_cache
        if self.audio_enabled_basic and self.auto_cache_video and self.cache_scope == "all":
            try:
                for ele in self._iter_audios(chain_top):
                    f = str(getattr(ele, "file", "") or "")
                    nm = str(getattr(ele, "name", "") or "")
                    mime = str(getattr(ele, "mime", "") or "")
                    if f.startswith(("http://", "https://")):
                        self._spawn(self._bg_capture_audio(sid, f, nm), name="vc_cache_audio")
                    elif os.path.isfile(f):
                        self._remember_cached(sid, os.path.basename(f), f, f, audio=True)
                    elif f:
                        self._spawn(self._bg_capture_audio(
                            sid, f, nm, inline=True, mime=mime), name="vc_cache_audio")
            except Exception:
                pass

    # ────────────── 工具1：search_bili_video ──────────────

    @register.tool(
        name="search_bili_video",
        description="搜索B站视频，返回结果列表（含标题/UP主/时长/播放量/简介）。用户要找B站视频时调用。",
        params={
            "type": "object",
            "properties": {"keyword": {"type": "string", "description": "搜索关键词"}},
            "required": ["keyword"],
        },
    )
    async def _tool_search(self, event, keyword: str) -> str:
        if not self.bili_enabled: return "B站功能未启用"
        try: rs = await search_bili(keyword, self.bili_search_n, self.bili_cookie)
        except Exception as e: return f"⚠️ 搜索失败：{e}"
        if not rs: return "未找到相关视频"
        lines = [f"🔍 搜索「{keyword}」结果："]
        for i, r in enumerate(rs, 1):
            d = r.get("duration", 0); desc = r.get("desc", "")
            lines.append(f"{i}. {r.get('title','')}\n   👤 {r.get('author','')} | ⏱ {d//60}:{d%60:02d} | 👁 {r.get('play',0)}\n   BV: {r.get('bvid','')}")
            if desc and self.search_show_desc: lines.append(f"   📝 {desc[:self.search_desc_max_chars]}")
        lines.append("\n→ send_video(bvid=...) 直接发送\n→ analyze_video(bvid=...) 分析")
        return "\n".join(lines)

    # ────────────── 工具2：send_video ──────────────

    async def _resolve_local_media(self, lp: str):
        """校验本地媒体路径。

        - 相对路径：必须在 data/ 内（防 `../` 逃逸）；
        - 绝对路径：必须是 ffprobe 能识别的有效音视频（duration>0），
          防止把任意文件当视频发送 / 上传给模型。
        """
        lp = (lp or "").strip()
        if not lp:
            return None, "缺少本地路径"
        base = Path(get_data_path()).resolve()
        if os.path.isabs(lp):
            real = os.path.realpath(lp)
            if not os.path.isfile(real):
                return None, f"找不到文件: {lp}"
            try:
                info = await get_video_info_async(real)
                dur = float((info or {}).get("duration") or 0)
            except Exception:
                dur = 0.0
            if dur <= 0:
                return None, f"不是有效的音视频文件: {lp}"
            return real, ""
        resolved = os.path.realpath(os.path.join(str(base), lp))
        if not (resolved == str(base) or resolved.startswith(str(base) + os.sep)):
            return None, "相对路径不能越出 data/ 目录"
        if not os.path.isfile(resolved):
            return None, f"找不到文件: {lp}（相对路径以 data/ 为基准）"
        return resolved, ""

    @staticmethod
    def _extract_resp_mid(resp) -> str:
        """从 OneBot send_action 响应里取 message_id（兼容 data.message_id / message_id）。"""
        try:
            if isinstance(resp, dict):
                data = resp.get("data")
                if isinstance(data, dict) and data.get("message_id") is not None:
                    return str(data["message_id"])
                if resp.get("message_id") is not None:
                    return str(resp["message_id"])
        except Exception:
            pass
        return ""

    @staticmethod
    def _qqo_display_id(platform_id: str) -> str:
        """QQ 官方适配器的显示 ID（与框架 Reply.message_id 同算法）。"""
        try:
            import hashlib
            return "qqo-" + hashlib.sha256(str(platform_id).encode("utf-8")).hexdigest()[:10]
        except Exception:
            return ""

    def _record_video_sent(self, sid: str, mids, *, title: str, bvid: str,
                           name: str, trigger: str = "tool", source: str = ""):
        """记录已发送视频台账（多个候选 mid 都记，引用时任一命中即可）。"""
        led = self._ledger
        if led is None:
            return
        seen = set()
        for mid in (mids if isinstance(mids, (list, tuple, set)) else [mids]):
            mid = str(mid or "").strip()
            if not mid or mid in seen:
                continue
            seen.add(mid)
            try:
                led.record(sid, mid, kind="video", title=title, bvid=bvid,
                           name=name, trigger=trigger, source=source or bvid)
            except Exception:
                logger.exception("[VC] 记录已发送视频台账失败（忽略）")
        # 平台没返回 message_id：退回按文件名兜底记录（引用内容带文件名/ BV 时仍可命中）
        if not seen and name:
            try:
                led.record(sid, "", kind="video", title=title, bvid=bvid,
                           name=name, trigger=trigger, source=source or bvid)
                seen.add("name")
            except Exception:
                logger.exception("[VC] 记录已发送视频台账失败（忽略）")
        if seen:
            self._schedule_ledger_save()

    def _record_qq_outgoing_bg(self, sid: str, out_path: str, title: str, bvid: str,
                               platform_message_id: str = ""):
        """QQ 直发成功后，后台补 message_history 归档（不 await、不影响发送速度/WS）。"""
        mh = getattr(self.ctx, "message_history", None)
        if mh is None:
            return

        async def _run():
            try:
                ad_name = str(sid).split(":", 1)[0]
                ad = None
                try:
                    ad = self.ctx.adapter_mgr.get_adapter(ad_name)
                except Exception:
                    ad = None
                platform = str(getattr(getattr(ad, "info", None), "platform", "") or "")
                cfg = getattr(getattr(ad, "info", None), "config", None) or {}
                self_id = str((cfg.get("self_id") or cfg.get("bot_pid") or "")
                              if isinstance(cfg, dict) else "")
                if not self_id:
                    self_id = str(getattr(getattr(ad, "bot", None), "self_id", "") or "")
                if not self_id:
                    self_id = str(getattr(ad, "self_id", "") or "")
                name = f"{bvid or 'local'}.mp4"
                sender_name = (getattr(getattr(ad, "bot", None), "self_nickname", None)
                               or getattr(getattr(ad, "info", None), "name", None))
                rec_id = await mh.record_outgoing(
                    sid, MessageChain([Video(out_path, name=name)]),
                    platform=platform, self_id=self_id, sender_name=sender_name)
                try:
                    await mh.finish_outgoing(rec_id, status="sent",
                                             platform_message_id=(platform_message_id or None))
                except Exception:
                    pass
            except Exception as e:
                logger.debug("[VC] 后台补发消息归档失败（忽略）: %s", e)

        self._spawn(_run(), name="vc_qq_archive")


    @register.tool(
        name="send_video",
        description="下载B站视频并发送到当前聊天平台（可压缩），也支持本地视频路径发送。用户要求下载/发B站视频时调用。传关键词返回候选列表。",
        params={
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "B站链接/BV号/搜索关键词"},
                "bvid": {"type": "string", "description": "已知BV号（优先）"},
                "local_path": {"type": "string", "description": "本地视频路径（相对 data/ 目录，或有效视频文件的绝对路径）"},
                "quality": {"type": "string", "description": "质量: low|medium|original", "default": ""},
            },
        },
    )
    async def _tool_send_video(self, event, target: str = "", bvid: str = "", local_path: str = "", quality: str = "") -> str:
        if not self._is_qq(event) and not self._event_can_video(event):
            # 事件没带 supported_elements 的适配器：再按能力元数据确认一次
            try:
                _ad = self.ctx.adapter_mgr.get_adapter(event.adapter.name)
                _can = bool(_ad) and await self._adapter_supports_video(_ad)
            except Exception:
                _can = False
            if not _can:
                return "当前平台不支持发送视频"
        sid = self._sid(event)
        # 防重发：同一个 BV 刚被自动发送过（窗口 180s），不再下载/发送第二遍。
        # 上下文标注可能因为时序/模型忽略而失效，这里是最后一道硬保险。
        if not local_path:
            _cand = str(bvid or "").strip()
            if not _cand and target:
                _m = re.search(r'(BV[0-9A-Za-z]{10})', target)
                if _m:
                    _cand = _m.group(1)
            _hit = self._recent_auto_hit(sid, _cand, target)
            if _hit:
                _age = int(time.time() - float(_hit[0]))
                if _hit[2] == "pending":
                    return f"⏳ 该视频正在自动下载发送中（{_age} 秒前开始），请勿重复发送。"
                return (f"✅ 该视频刚刚已自动发送过（《{_hit[1]}》，"
                        f"{_age} 秒前），无需重发。")
        if local_path:
            # 本地文件：相对路径必须在 data/ 内；绝对路径必须是有效音视频
            lp, err = await self._resolve_local_media(local_path)
            if not lp:
                return f"⚠️ {err}"
            q = quality or self.send_video_quality
            # 压缩
            os.makedirs(self.other_cache_dir, exist_ok=True)
            out_path = lp if q == "original" else self._compression_cache_path(
                self.other_cache_dir, "send_local", lp, 360 if q == "low" else 720,
                32 if q == "low" else 28)
            try:
                if q == "low":
                    out_path = await self._compress_cached(lp, out_path, max_width=360, crf=32)
                elif q == "medium":
                    out_path = await self._compress_cached(lp, out_path, max_width=720, crf=28)
                elif q == "original":
                    out_path = lp
                else:
                    out_path = await self._compress_cached(lp, out_path, max_width=720, crf=28)
            except Exception as e:
                logger.warning("[VC] 本地视频压缩失败，改发原文件: %s", e)
                out_path = lp
            try:
                ad = self.ctx.adapter_mgr.get_adapter(event.adapter.name)
                platform = str(getattr(getattr(ad, "info", None), "platform", "") or "").strip().lower()
                if platform == "qq official":
                    return await self._send_video_official(
                        ad, sid, out_path, "", Path(lp).name, 0, q, trigger="tool", source=lp)
                if platform != "qq":
                    return await self._send_generic_video(
                        ad, sid, out_path, "", Path(lp).name, 0, q, trigger="tool", source=lp)
                cl = ad.get_client()
                # 同 _send_video_by_bvid：框架默认 10 秒超时对"发视频"远远不够
                _send_to = 180
                resp = None
                if "gm:" in sid:
                    resp = await cl.send_action("send_group_msg", {"group_id": int(sid.split(":")[-1]), "message": [{"type": "video", "data": {"file": out_path}}]}, timeout=_send_to)
                elif "dm:" in sid:
                    resp = await cl.send_action("send_private_msg", {"user_id": int(sid.split(":")[-1]), "message": [{"type": "video", "data": {"file": out_path}}]}, timeout=_send_to)
                else: return "无法判断群聊/私聊"
                _mid = self._extract_resp_mid(resp)
                self._record_video_sent(
                    sid, _mid, title=Path(lp).name, bvid="",
                    name=Path(out_path).name, trigger="tool", source=lp)
                self._record_qq_outgoing_bg(sid, out_path, Path(lp).name, "", _mid)
            except Exception as e:
                msg = str(e)
                if "超时" in msg or "timeout" in msg.lower():
                    return ("⚠️ 发送超时（视频可能仍在发送中）：协议端上传视频较慢，"
                            "**请不要重发** —— 重发会导致群里出现多条相同视频。\n"
                            f"   原始错误: {msg}")
                return f"⚠️ 发送失败：{msg}"
            return f"✅ 已发送本地视频：{Path(lp).name} | 质量: {q}"
        if bvid:
            bv = bvid.strip()
            if not bv.startswith("BV"): bv = (await extract_bvid(bv)) or ""
            if bv: return await self._send_video_by_bvid(event, bv, quality)
        if target:
            bv = await extract_bvid(target, self.dl_timeout)
            if bv: return await self._send_video_by_bvid(event, bv, quality)
        keyword = (target or "").strip()
        if not keyword: return "请提供B站链接/BV号/搜索关键词"
        try: rs = await search_bili(keyword, self.bili_search_n, self.bili_cookie)
        except Exception as e: return f"⚠️ 搜索失败：{e}"
        if not rs: return f"未找到「{keyword}」相关视频"
        lines = [f"🔍 搜索「{keyword}」结果："]
        for i, r in enumerate(rs, 1):
            d = r.get("duration", 0); desc = r.get("desc", "")
            lines.append(f"{i}. {r.get('title','')}\n   👤 {r.get('author','')} | ⏱ {d//60}:{d%60:02d} | 👁 {r.get('play',0)}")
            if desc and self.search_show_desc: lines.append(f"   📝 {desc[:self.search_desc_max_chars]}")
            lines.append(f"   BV: {r.get('bvid','')}")
        lines.append("\n→ send_video(bvid=BVxxx)")
        return "\n".join(lines)

    async def _send_video_by_bvid(self, event, bvid: str, quality: str = "", sid: str = "",
                                  adapter_name: str = "", info: dict | None = None,
                                  trigger: str = "tool", source: str = "") -> str:
        """发送B站视频到当前会话。

        - QQ（OneBot）：内置 NapCat 分块上传防断连；
        - QQ 官方：桥接优先，缺失则官方 OpenAPI 直传；
        - 其它平台：走框架通用发送链（Video 元素），由适配器自己上传。
        event 可为 None（auto_send 钩子 discard 后用 adapter_name 参数代替）
        """
        # BV 号规范化：bot 传进来的值可能带空格/换行，或整个链接。
        # 不处理的话会原样发给 B站 → 返回 code=-400（请求错误），报错很难懂。
        logger.info("[VCDIAG] a) send_video 进入 raw=%r", bvid)
        _raw_bvid = str(bvid or "")
        bvid = self._normalize_bvid(_raw_bvid)
        logger.info("[VCDIAG] b) bvid 规范化 -> %s", bvid)
        if not bvid:
            # 可能是 b23.tv 短链 / 带短链的分享文本 → 联网解析一次
            try:
                bvid = await extract_bvid(_raw_bvid, self.dl_timeout)
            except Exception:
                bvid = ""
        if not bvid:
            return ("⚠️ 没有解析出有效的 BV 号。请传 BV 号本身（形如 BV1xx411c7mD），"
                    "或完整的 B站视频链接 / b23.tv 短链。")
        if info is None:
            logger.info("[VCDIAG] c) 开始请求B站视频信息（网络）…")
        else:
            logger.info("[VCDIAG] c) 使用预取到的视频信息 title=%r", info.get("title"))
        try:
            if info is None:
                info = await get_bili_info(bvid, self.bili_cookie)
        except Exception as e:
            # 把 B站的 code 翻译成人话，方便用户判断是"视频没了"还是"参数不对"
            msg = str(e)
            if "-400" in msg:
                return (f"⚠️ 获取信息失败：B站返回「请求错误」。"
                        f"通常是 BV 号无效或视频不存在（已删除/私密）。\n"
                        f"   BV: {bvid}\n   原始报错: {msg}")
            return f"⚠️ 获取信息失败：{msg}（BV: {bvid}）"
        logger.info("[VCDIAG] d) 拿到视频信息 title=%r", info.get("title"))
        d = info.get("duration", 0); title = info.get("title", bvid)
        if self.bili_max_dl and d > self.bili_max_dl:
            return f"⏱ 「{title}」时长{d}s超上限，不下发"
        os.makedirs(self.bili_cache_dir, exist_ok=True)
        q = quality or self.bili_download_quality
        try:
            # 发送、自动发送与分析必须共用同一把 BV 锁，避免并发写同一缓存。
            async with self._session_lock(f"bili:{bvid}"):
                path, _ = await download_bili_video(bvid, self.bili_cache_dir, info=info,
                    cookie=self.bili_cookie, timeout=self.dl_timeout, max_seconds=self.bili_max_dl,
                    quality=q, parallel_parts=self.bili_download_parallel_parts)
        except Exception as e: return f"⚠️ 下载失败：{e}"
        # 预取转写（字幕/ASR）：让转写与「LLM 读消息 → 决定分析」的回合重叠
        try:
            if self.auto_cache_video and self.audio_enabled and self._any_group_needs_stt():
                await self._start_transcript_task(path, bvid=bvid,
                                                  cid=int((info or {}).get("cid") or 0))
        except Exception as e:
            logger.debug("[VC] 预取转写失败（忽略）: %s", e)
        # 下载后是否再压缩：只在 compress_quality 比下载质量更低时才有意义
        _rank = {"low": 1, "medium": 2, "original": 3}
        cq = self.bili_compress_quality
        if cq and cq != "original" and _rank.get(cq, 3) < _rank.get(q, 3):
            try:
                width, crf = (360, 32) if cq == "low" else (720, 28)
                compressed = self._compression_cache_path(
                    self.bili_cache_dir, f"send_{bvid}", path, width, crf)
                out_path = await self._compress_cached(path, compressed,
                                                       max_width=width, crf=crf)
            except Exception as e:
                logger.warning("[VC] B站视频压缩失败，改发原文件: %s", e)
                out_path = path
        else:
            out_path = path

        send_sid = sid or (self._sid(event) if event else "")
        if not send_sid: return "⚠️ 无法获取会话ID"
        ad_name = adapter_name or (event.adapter.name if event and hasattr(event, 'adapter') else "")
        if not ad_name: return "⚠️ 无法获取 adapter"
        try:
            ad = self.ctx.adapter_mgr.get_adapter(ad_name)
            platform = str(getattr(getattr(ad, "info", None), "platform", "") or "").strip().lower()
            # QQ 官方机器人：send_action 那套 OneBot 原始接口不存在，走专用路径
            if platform == "qq official":
                return await self._send_video_official(
                    ad, send_sid, out_path, bvid, title, d, q, trigger=trigger, source=source)
            # 非 QQ 平台（Telegram / Discord / 微信 / WebChat…）：走框架通用发送链，
            # 只要适配器声明支持 video，就由它自己上传，不依赖任何 QQ 原始接口
            if platform != "qq":
                return await self._send_generic_video(
                    ad, send_sid, out_path, bvid, title, d, q, trigger=trigger, source=source)
            cl = ad.get_client()
            is_group = "gm:" in send_sid
            target_id = int(send_sid.split(":")[-1])

            # ── NapCat 分块上传（第三方扩展 action，**默认关闭**，配置可开） ──
            file_ref = out_path  # 兜底/默认：直接发本地路径
            try:
                file_size = Path(out_path).stat().st_size
            except Exception:
                file_size = 0
            if self.napcat_stream and file_size > 1024 * 1024 and not self._stream_unsupported:
                try:
                    filename = f"{bvid}.mp4"
                    chunk_size = 512 * 1024
                    total_chunks = max(1, math.ceil(file_size / chunk_size))
                    stream_id = uuid.uuid4().hex
                    sha256 = await asyncio.to_thread(_file_sha256, out_path)
                    retention = 600000
                    with open(out_path, "rb") as f:
                        for ci in range(total_chunks):
                            chunk = await asyncio.to_thread(f.read, chunk_size)
                            if not chunk: break
                            encoded = await asyncio.to_thread(_b64_chunk, chunk)
                            _raise_for_stream(await cl.send_action("upload_file_stream", {
                                "stream_id": stream_id, "chunk_index": ci,
                                "total_chunks": total_chunks, "file_size": file_size,
                                "filename": filename, "expected_sha256": sha256,
                                "file_retention": retention,
                                "chunk_data": encoded,
                            }, timeout=120))
                    resp = await cl.send_action("upload_file_stream", {
                        "stream_id": stream_id, "is_complete": True,
                        "total_chunks": total_chunks, "file_size": file_size,
                        "filename": filename, "expected_sha256": sha256,
                        "file_retention": retention,
                    }, timeout=120)
                    _raise_for_stream(resp)
                    napcat_path = _extract_stream_path(resp)
                    if napcat_path:
                        file_ref = napcat_path
                except Exception as e:
                    msg = str(e).lower()
                    if "不支持" in msg or "unsupported" in msg or "unknown action" in msg or "not found" in msg:
                        self._stream_unsupported = True  # 记住：本次运行不再尝试
                    logger.info("[VC] stream 上传不可用，降级直接发路径: %s", e)

            # 发送视频（file_ref 是 NapCat 引用路径或本地路径）
            # 显式给足超时：发视频要走 highway 上传（整段读进内存再传），
            # 框架默认超时常常不够 —— 超时会让上层误判失败并重发。
            _send_to = 180
            resp = None
            if is_group:
                resp = await cl.send_action("send_group_msg", {
                    "group_id": target_id,
                    "message": [{"type": "video", "data": {"file": file_ref, "name": f"{bvid}.mp4"}}],
                }, timeout=_send_to)
            else:
                resp = await cl.send_action("send_private_msg", {
                    "user_id": target_id,
                    "message": [{"type": "video", "data": {"file": file_ref, "name": f"{bvid}.mp4"}}],
                }, timeout=_send_to)
            _mid = self._extract_resp_mid(resp)
            self._record_video_sent(
                send_sid, _mid, title=title, bvid=bvid,
                name=f"{bvid}.mp4", trigger=trigger, source=source or bvid)
            self._record_qq_outgoing_bg(send_sid, out_path, title, bvid, _mid)
        except Exception as e:
            msg = str(e)
            # 超时 ≠ 发送失败：协议端很可能**还在上传**。这时必须明确提示
            # bot 不要重发，否则群里会重复出现同一个视频。
            if "超时" in msg or "timeout" in msg.lower():
                return ("⚠️ 发送超时（视频可能仍在发送中）：协议端上传视频较慢，"
                        "**请不要重发** —— 重发会导致群里出现多条相同视频。\n"
                        f"   原始错误: {msg}")
            return f"⚠️ 发送失败：{msg}"
        return f"✅ 已发送：{title}\nBV: {bvid} | ⏱ {d//60}:{d%60:02d} | 质量: {q}\n📁 本地路径: {out_path}"

    # ────────────── QQ 官方机器人发送路径 ──────────────

    @staticmethod
    def _official_ready_for_video(ad) -> bool:
        """qqbot-fullmsg-bridge 是否已把「Video→File + file_type=2」装到该适配器。"""
        try:
            from core.adapter.capabilities import IMCapability
            cap = ad.get_capability(IMCapability)
        except Exception:
            cap = getattr(ad, "im", None) or ad
        if cap is None:
            return False
        return (bool(getattr(getattr(cap, "_upload_file", None), "_kira_bridge_ftype", False))
                and "_send_message" in getattr(cap, "__dict__", {}))

    @staticmethod
    async def _adapter_supports_video(ad) -> bool:
        """适配器是否声明支持发送 video 元素（3.x 能力元数据 / 2.x message_types）。"""
        try:
            from core.adapter.capabilities import IMCapability
            cap = ad.get_capability(IMCapability)
        except Exception:
            cap = getattr(ad, "im", None) or ad
        try:
            meta = await cap.get_message_metadata()
            els = getattr(meta, "supported_elements", None) or []
            return "video" in {str(e).strip().lower() for e in els}
        except Exception:
            pass
        try:
            els = getattr(ad, "_legacy_message_types", None) or getattr(ad, "message_types", None) or []
            return "video" in {str(e).strip().lower() for e in els}
        except Exception:
            return False

    async def _send_generic_video(self, ad, sid: str, out_path: str, bvid: str,
                                  title: str, duration: int, quality: str,
                                  trigger: str = "tool", source: str = "") -> str:
        """非 QQ 平台：走框架通用发送链（Video 元素），由适配器自己上传。"""
        if not await self._adapter_supports_video(ad):
            return "⚠️ 当前平台不支持发送视频"
        try:
            name = f"{bvid or Path(out_path).stem}.mp4"
            res = await self.ctx.send_message_chain(sid, MessageChain([Video(out_path, name=name)]))
            if res is not None and getattr(res, "ok", True):
                self._record_video_sent(
                    sid, getattr(res, "message_id", None), title=title, bvid=bvid,
                    name=name, trigger=trigger, source=source or bvid)
                return self._sent_ok_text(title, bvid, duration, quality, out_path)
            return f"⚠️ 发送失败：{getattr(res, 'err', '') or '未知错误'}"
        except Exception as e:
            return f"⚠️ 发送失败：{e}"

    @staticmethod
    def _sent_ok_text(title: str, bvid: str, duration: int, quality: str, out_path: str) -> str:
        name = title or Path(out_path).name
        if bvid:
            return (f"✅ 已发送：{name}\nBV: {bvid} | ⏱ {duration//60}:{duration%60:02d} | "
                    f"质量: {quality}\n📁 本地路径: {out_path}")
        return f"✅ 已发送本地视频：{name}"

    async def _send_video_official(self, ad, sid: str, out_path: str, bvid: str,
                                   title: str, duration: int, quality: str,
                                   trigger: str = "tool", source: str = "") -> str:
        """QQ 官方机器人发视频（file_type=2，原生可播放）。"""
        limit = 30 * 1024 * 1024
        try:
            size = os.path.getsize(out_path)
        except OSError:
            size = 0
        if size > limit:
            try:
                dst = self._compression_cache_path(
                    self.bili_cache_dir, f"official_{bvid or 'local'}", out_path, 720, 30)
                out_path = await self._compress_cached(out_path, dst, max_width=720, crf=30)
                size = os.path.getsize(out_path)
            except Exception as e:
                logger.warning("[VC] 官方视频压到 30MB 以内失败: %s", e)
        if size > limit:
            return (f"⚠️ 视频 {size / 1048576:.1f}MB 超过 QQ 官方 30MB 限制，未发送；"
                    f"可把「B站压缩质量」调成 low 后重试")

        if self._official_ready_for_video(ad):
            try:
                res = await self.ctx.send_message_chain(
                    sid, MessageChain([Video(out_path, name=f"{bvid or 'video'}.mp4")]))
                if res is not None and getattr(res, "ok", False):
                    self._record_video_sent(
                        sid, getattr(res, "message_id", None), title=title, bvid=bvid,
                        name=f"{bvid or 'video'}.mp4", trigger=trigger, source=source or bvid)
                    return self._sent_ok_text(title, bvid, duration, quality, out_path)
                logger.warning("[VC] 官方发送（桥接）未成功: %s",
                               getattr(res, "err", "") if res is not None else "no result")
            except Exception as e:
                logger.warning("[VC] 官方发送（桥接）异常: %s", e)
        return await self._official_upload_and_send(
            ad, sid, out_path, bvid, title, duration, quality, trigger=trigger, source=source)

    async def _official_upload_and_send(self, ad, sid: str, out_path: str, bvid: str,
                                        title: str, duration: int, quality: str,
                                        trigger: str = "tool", source: str = "") -> str:
        """不依赖桥接的官方直传：POST /v2/(groups|users)/…/files (file_type=2) → msg_type=7。"""
        client = ad.get_client() if hasattr(ad, "get_client") else None
        if client is None:
            return "⚠️ QQ 官方机器人未连接"
        try:
            from botpy.http import Route
        except Exception:
            return "⚠️ 缺少 qq-botpy，无法上传视频"

        parts = sid.split(":", 2)
        is_group = len(parts) >= 2 and parts[1] == "gm"
        target = parts[-1]
        try:
            raw = await asyncio.to_thread(Path(out_path).read_bytes)
            b64 = (await asyncio.to_thread(base64.b64encode, raw)).decode("ascii")
        except Exception as e:
            return f"⚠️ 读取视频失败：{e}"
        payload = {"file_type": 2, "file_data": b64, "srv_send_msg": False,
                   "file_name": f"{bvid or 'video'}.mp4"}
        if is_group:
            payload["group_openid"] = target
            route = Route("POST", "/v2/groups/{group_openid}/files", group_openid=target)
        else:
            payload["openid"] = target
            route = Route("POST", "/v2/users/{openid}/files", openid=target)
        try:
            resp = await client.api._http.request(route, json=payload)
        except Exception as e:
            return f"⚠️ 官方媒体上传失败：{e}"
        file_info = resp.get("file_info") if isinstance(resp, dict) else getattr(resp, "file_info", None)
        if not file_info:
            return "⚠️ 官方媒体上传未返回 file_info"

        # 被动回复：msg_id 必须是收到的那条消息，msg_seq 同一 msg_id 最多 5 次
        try:
            from core.adapter.capabilities import IMCapability
            cap = ad.get_capability(IMCapability)
        except Exception:
            cap = getattr(ad, "im", None) or ad
        reply_id, seq = "", 1
        try:
            ids = cap._group_reply_ids if is_group else cap._direct_reply_ids
            reply_id = str(ids.get(target) or "")
            if reply_id:
                key = (is_group, target, reply_id)
                seq = int(cap._reply_msg_seqs.get(key, 0)) + 1
                if seq > 5:
                    return "⚠️ 该消息的被动回复次数已用完（5 次），让用户再发一条消息后重试"
        except Exception:
            pass
        kwargs = {"group_openid": target} if is_group else {"openid": target}
        kwargs.update({"msg_type": 7, "media": {"file_info": file_info}})
        if reply_id:
            kwargs["msg_id"] = reply_id
            kwargs["msg_seq"] = seq
        try:
            send = client.api.post_group_message if is_group else client.api.post_c2c_message
            sent = await send(**kwargs)
        except Exception as e:
            return f"⚠️ 官方视频发送失败：{e}"
        if reply_id:
            try:
                cap._reply_msg_seqs[(is_group, target, reply_id)] = seq
            except Exception:
                pass
        # 记录台账：QQ 官方返回平台 id，引用时 Reply.message_id 用 qqo- 显示 ID
        raw_id = ""
        try:
            raw_id = str(getattr(sent, "id", None) or (sent.get("id") if isinstance(sent, dict) else "") or "")
        except Exception:
            raw_id = ""
        mids = [raw_id] if raw_id else []
        if raw_id:
            disp = self._qqo_display_id(raw_id)
            if disp:
                mids.append(disp)
        self._record_video_sent(sid, mids, title=title, bvid=bvid,
                                name=Path(out_path).name, trigger=trigger,
                                source=source or bvid)
        # 官方直传同样不走 send_message_chain：后台补一条消息归档（不阻塞发送）
        self._record_qq_outgoing_bg(sid, out_path, title, bvid, raw_id)
        return self._sent_ok_text(title, bvid, duration, quality, out_path)

    # ────────────── 工具3：analyze_video（分析开关控制） ──────────────

    @register.tool(
        name="analyze_video",
        description=("分析视频或音频内容。支持聊天平台视频/语音消息/B站视频/本地音视频路径。首次返回session_id，追问传回。"
                     "只看某一段时间就传 start_sec/end_sec（数字秒）；一次看多段传 segments=[[起,止],...]（最多5段、每段≤300秒）。"
                     "时间段分析会复用已下载的文件，不会重新下载。"
                     "纯音频（语音/音乐/mp3 等）走同一工具：会交给能听音频的模型组，"
                     "这时不要描述画面，也不要把听不清的内容编造成歌词或对话。"
                     "【重要】首次分析是**后台进行**的：本工具会立刻返回一句「已开始分析」，"
                     "你这时只要告诉用户「正在看，稍等一下」即可，**绝对不要猜测或编造视频内容**；"
                     "分析完成后系统会把结果送给你，那时再正式回答用户。"
                     "追问（带 session_id）是同步的，直接拿结果回答即可。"
                     "追问是同一会话的**连续对话**：每次都会带上这个会话的历史——首轮发去的媒体（native 组是视频、frames 组是关键帧拼图）、"
                     "首轮分析结论和之前的追问问答，和多模态对话一样可以直接顺着问画面细节，不用重复分析。"
                     "想额外看某一时段的画面，传 need_frames=true 会在本次追问里**补充**关键帧（默认补全片拼图）；"
                     "配合 start_sec/end_sec（或 segments）只抽那几段；不传 need_frames 就不会额外抽帧。"
                     "用户指定了模型（如「用 Agnes 分析」）就传 model=那个名字；"
                     "**同一次对话里后续的每次调用（包括追问）都要继续带上同一个 model**，"
                     "否则会退回默认模型组、可能答非所问。"
                     "不确定有哪些可选就先不传，传错时返回值会列出全部模型组。"
                     "同一个视频不要重复调用本工具——若已在分析中，返回值会告诉你。"),
        params={
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "留空=完整分析"},
                "bvid": {"type": "string", "description": "B站BV号"},
                "deep_analysis": {"type": "boolean", "description": "深度视觉分析", "default": False},
                "local_path": {"type": "string", "description": "本地音视频路径（相对 data/ 或有效音视频文件的绝对路径）"},
                "session_id": {"type": "string", "description": "追问用session_id"},
                "need_frames": {"type": "boolean", "description": "追问时是否【额外补充】画面帧（默认 false：首轮的媒体已经在会话历史里，不额外抽帧）；可配合 start_sec/end_sec 只抽某一段", "default": False},
                "model": {"type": "string", "description": "指定用哪个模型组（填别名/模型名/组号，如 \"Agnes\"）；不填则按优先级自动选"},
                "start_sec": {"type": "number", "description": "只分析从第几秒开始（数字秒）", "default": 0},
                "end_sec": {"type": "number", "description": "分析到第几秒结束；传 0 = 到视频结尾", "default": 0},
                "segments": {
                    "type": "array",
                    "description": "多段分析：[[起秒,止秒],[起秒,止秒]]，最多5段、每段≤300秒",
                    "items": {"type": "array", "items": {"type": "number"}},
                },
            },
        },
    )
    async def _tool_analyze(self, event, question: str = "", bvid: str = "",
                             deep_analysis: bool = False, local_path: str = "",
                             session_id: str = "",
                             start_sec: float = 0, end_sec: float = 0,
                             segments=None, model: str = "",
                             need_frames: bool = False) -> str:
        """提交入口（L1：永不阻塞）。

        这里只做「参数校验 + 立即返回的轻量查询」，任何重活都交给后台任务。
        这样工具调用毫秒级返回，既不在主 LLM 链路上阻塞，也不受框架
        「工具调用超时」限制。
        """
        if not self.video_analysis_enabled:
            return "⚠️ 视频分析功能已关闭，可在 WebUI 启用"

        profile_spec = None
        if model.strip():
            profile_spec = self._find_profile(model)
            if profile_spec is None:
                return (f"⚠️ 找不到名为「{model}」的模型组。"
                        f"当前可用：{self._list_profiles_text()}")
        segs, err = self._parse_segments(start_sec, end_sec, segments)
        if err: return f"⚠️ {err}"

        sid = self._sid(event)
        if not sid: return "无法获取会话ID"
        audio_mode = False

        # ① 已有 session_id：轻量分支（不下载、不抽帧）
        if session_id:
            sess = self._get_by_session_id(session_id)
            if not sess: return f"⚠️ session_id={session_id} 不存在"
            # 不按聊天限制归属：KiraAI 的跨会话（KSM 会话合并/跨窗口路由）与子代理
            # 都可能带着别的 sid 来追问；只要 session_id 全局唯一（源内容 md5 前 12 位）即可。
            # 只有同聊天才登记进该 sid 的会话表（跨会话登记会动那个 sid 的 LRU 上限，
            # 可能误把别人的会话降级/淘汰）。
            _owner = getattr(sess, "sid", "") or ""
            if not _owner or _owner == sid:
                self._register_session(sess, sid)
            if question and need_frames:
                # 追问 + 额外补帧：这里的 segs 只是「补帧的范围」（不是新的时间段分析）
                return await self._submit_or_run(
                    sid, "followup", question=question, model_spec=profile_spec,
                    sess=sess, title=sess.title, need_frames=True, frame_ranges=segs)
            if segs:
                # 时间段分析要重新抽帧 → 按首次分析处理（占并发槽、可异步）
                return await self._submit_or_run(
                    sid, "segment", segs=segs, question=question,
                    model_spec=profile_spec, sess=sess,
                    title=sess.title, detail=f"时间段 {self._seg_label(segs)}")
            if question:
                # 音频会话的追问同样要调用模型（不是视频那种"拼图已在内存"的秒回），
                # 所以照样占并发槽，避免一个群连问多个音频把 CPU/带宽打满。
                return await self._submit_or_run(
                    sid, "followup", question=question, model_spec=profile_spec,
                    sess=sess, title=sess.title)
            return (f"📌 session_id={session_id}\n🤖 {sess.analysis_model}\n"
                    f"{self._link_line(sess.host_url)}━━━\n{sess.analysis[:500]}\n━━━\n"
                    f"追问用 session_id=\"{session_id}\"")

        # ② 解析来源（只有 b23 短链解析与本地路径检查会 await，都是轻量网络/文件操作）
        source_url = ""; source_type = ""; bvid = bvid or ""

        if bvid:
            bvid = bvid.strip()
            if not bvid.startswith("BV"):
                bvid = (await extract_bvid(bvid)) or ""
            if not bvid:
                return ("⚠️ 没从 bvid 参数里认出有效的 BV 号。"
                        "请传 BV 号（如 BV1xx411c7mD）或完整链接；"
                        "要分析本地文件请用 local_path 参数。")
            source_type = "bilibili"; source_url = f"https://www.bilibili.com/video/{bvid}"
        elif local_path:
            _lp, _err = await self._resolve_local_media(local_path)
            if not _lp:
                return f"⚠️ {_err}"
            source_url = _lp
            source_type = "local"
            audio_mode = bool(self._AUDIO_EXT_RE.search(source_url))
        else:
            pend = self._pending.pop(sid, None)
            if pend:
                source_url = pend["url"]; source_type = "onebot"
                m = BVID_RE.search(source_url)
                if m: bvid = m.group(0); source_type = "bilibili"
                # 纯音频占位没有 URL（QQ 的 Record 是 base64）→ 用已落盘的缓存
                if str(pend.get("kind") or "") == "audio" and not source_url.startswith(("http://", "https://")):
                    cached_a = self._cached_audios.get(sid) or []
                    if cached_a and os.path.isfile((cached_a[-1] or {}).get("path", "")):
                        source_url = cached_a[-1]["path"]
                        source_type = "local"
                        audio_mode = True
            else:
                # 兜底：用该会话最近缓存的视频
                # （插件 reload 后 _pending 会被清空，但缓存文件还在）
                cached = self._cached_videos.get(sid) or []
                if cached:
                    latest = cached[-1]
                    if os.path.isfile(latest.get("path", "")):
                        source_url = latest["path"]; source_type = "local"
                if not source_url:
                    # 再兜底：最近缓存的纯音频（同样在 reload 后仍然可用）
                    cached_a = self._cached_audios.get(sid) or []
                    if cached_a and os.path.isfile((cached_a[-1] or {}).get("path", "")):
                        source_url = cached_a[-1]["path"]; source_type = "local"
                        audio_mode = True
                if not source_url:
                    olds = self._list_sessions(sid)
                    if olds:
                        cur = olds[0]
                        # 有历史会话但没指视频 → 当作追问（轻量）
                        if question:
                            return await self._submit_or_run(
                                sid, "followup", question=question,
                                model_spec=profile_spec, sess=cur, title=cur.title)
                        return (f"🔁 已有{len(olds)}个历史，最新session_id={cur.session_id}\n"
                                f"🤖 {cur.analysis_model}\n{self._link_line(cur.host_url)}━━━\n"
                                f"{cur.analysis[:300]}\n━━━\n追问用 session_id=\"{cur.session_id}\"")
                    return "当前无视频"

        # ③ 同一视频已有会话
        sess_id = hashlib.md5(source_url.encode()).hexdigest()[:12]
        if sess_id in self._sessions:
            cur = self._sessions[sess_id]
            self._register_session(cur, sid)
            if segs:
                return await self._submit_or_run(
                    sid, "segment", segs=segs, question=question,
                    model_spec=profile_spec, sess=cur,
                    title=cur.title, detail=f"时间段 {self._seg_label(segs)}")
            if question:
                return await self._submit_or_run(
                    sid, "followup", question=question, model_spec=profile_spec,
                    sess=cur, title=cur.title)
            if deep_analysis and cur.analysis_mode == "AI_summary" and not cur.grids_base64:
                return await self._submit_or_run(
                    sid, "first", deep=True, question=question,
                    model_spec=profile_spec, sess_id=sess_id, source_url=source_url,
                    source_type="bilibili", bvid=bvid,
                    title=cur.title, detail="深度补充分析")
            return (f"🔁 已有分析\n📌 session_id={sess_id}\n🤖 {cur.analysis_model}\n"
                    f"{self._link_line(cur.host_url)}━━━\n{cur.analysis[:400]}\n━━━\n"
                    f"追问用 session_id=\"{sess_id}\"")

        # ④ 首次分析（重活）→ 提交后台
        # 标题：B站此刻只有 BV 号（真实标题要等下载后才知道），先给个可读的标识；
        #      通告里会用后台拿到的真实标题覆盖。
        title = ""
        detail = ""
        if source_type == "bilibili":
            title = bvid
            detail = "B站视频"
        elif audio_mode:
            title = os.path.basename(source_url) or "音频"
            for c in (self._cached_audios.get(sid) or [])[::-1]:
                if c.get("path") == source_url and c.get("orig_name"):
                    title = str(c["orig_name"]); break
            detail = "纯音频"
        else:
            title = os.path.basename(source_url) or "视频"
            # 本地/QQ 视频：尽量用缓存里记录的原始文件名（更可读）
            for c in (self._cached_videos.get(sid) or [])[::-1]:
                if c.get("path") == source_url and c.get("orig_name"):
                    title = str(c["orig_name"]); break
            detail = ""
        if audio_mode:
            # 音频没有 B站流程，用固定来源类型交给执行体分流
            source_type = "audio"
        return await self._submit_or_run(
            sid, "first", question=question, model_spec=profile_spec,
            sess_id=sess_id, source_url=source_url, source_type=source_type,
            bvid=bvid, deep=deep_analysis, segments=segs,
            title=title, detail=detail)

    @staticmethod
    def _seg_label(segs) -> str:
        if not segs:
            return ""
        if len(segs) == 1:
            return f"{_ts(segs[0][0])}-{_ts(segs[0][1])}"
        return f"{len(segs)} 段"

    async def _submit_or_run(self, sid: str, kind: str, **kw) -> str:
        """决定「同步执行」还是「提交后台」，然后按对应文案返回。

        同步只用于两类轻量场景：
          - 追问（followup）：拼图已在内存，秒级出结果
          - 异步开关关闭时的首次/时间段分析（此时用软预算兜住框架超时）
        """
        sess = kw.pop("sess", None)
        title = kw.pop("title", "") or ""
        detail = kw.pop("detail", "") or ""
        question = kw.pop("question", "") or ""
        # 兼容两种调用方写法（segs= 与 segments=），并确保不残留到 **kw
        segs = kw.pop("segs", None) or kw.pop("segments", None)
        model_spec = kw.pop("model_spec", None)
        # 防御：这些键已由具名参数承接，**绝不能**再随 **kw 传下去
        # （否则会与形参撞名 → TypeError，时间段分析会 100% 失败）
        for _k in ("segs", "segments", "question", "model_spec", "sess", "title", "detail"):
            kw.pop(_k, None)
        # 媒体类型只影响文案（音频通告/受理提示），不改变调度
        media_kind = "audio" if ((sess is not None and getattr(sess, "source", "") == "audio")
                                 or kw.get("source_type") == "audio") else "video"

        run_sync = (kind == "followup" and not self.async_followup) \
            or (kind != "followup" and not self.async_analyze)

        dup_key = self._dup_key_for(kind, kw, sess, segs, question)
        # 重复调用防护：同一会话同一来源（且同一时间段）已有在跑的任务 → 不重复开跑
        dup = self._find_duplicate(sid, dup_key)
        if dup is not None:
            return (f"ℹ️ 该分析已在后台进行中（任务号 {dup.task_id}），"
                    f"完成后会自动把结果交给你。\n"
                    "现在只用一句话告诉用户「已经在看了，稍等一下」，不要重复调用本工具。")

        if run_sync:
            return await self._run_sync(kind, sid, sess=sess, question=question,
                                        segs=segs, model_spec=model_spec,
                                        media_kind=media_kind, **kw)

        # ── 异步提交 ──
        task = self._submit_task(
            sid, kind, title, detail,
            runner=lambda t: self._execute(t, kind, sess=sess, question=question,
                                           segs=segs, model_spec=model_spec, **kw),
            dup_key=dup_key, media_kind=media_kind)
        if task.state == "queued":
            return self._ack_queued(task)
        return self._ack_submitted(task, self._running_count(sid))

    @staticmethod
    def _dup_key_for(kind: str, kw: dict, sess, segs=None, question: str = "") -> str:
        """去重键：同一会话 + 同一来源 + 同一类型（+ 同一时间段 + 同一问题）→ 视为重复调用

        ⚠️ 时间段必须进 key：否则「先看 0~60s、再看 100~160s」会被误判成重复调用，
        第二个请求直接被拦下（用户换个时间段问就永远得不到回答）。
        同理，显式问题也要进 key：「看 0~10s」和「看 0~10s 并回答某问题」是两回事。
        """
        if kind == "followup":
            return ""
        key = kw.get("source_url") or (sess.session_id if sess else "")
        if not key:
            return ""
        parts = [kind, key]
        if kind == "segment":
            seg_tag = ",".join(f"{float(s):.0f}-{float(e):.0f}" for s, e in (segs or []))
            parts.append(seg_tag)
        if question:
            parts.append(question.strip()[:80])
        return ":".join(parts)

    def _find_duplicate(self, sid: str, dup_key: str):
        """同一会话里是否已有等价任务在跑（防止 bot 重复调用导致重复下载/扣费）"""
        if not dup_key:
            return None
        for t in self._tasks.values():
            if t.sid != sid or t.state not in ("queued", "running"):
                continue
            if t._dup_key and t._dup_key == dup_key:
                return t
        return None

    async def _run_sync(self, kind: str, sid: str, sess=None, question: str = "",
                        segs=None, model_spec=None, media_kind: str = "video",
                        **kw) -> str:
        """同步执行：用 **本插件自己的软预算** 兜住，与框架工具超时脱钩。

        即使被框架 wait_for 掐断，任务也会转后台并最终发通告（实测有效）。
        """
        task = self._submit_task(
            sid, "followup" if kind == "followup" else kind,
            kw.get("title", "") or (sess.title if sess else ""),
            kw.get("detail", "") or "",
            runner=lambda t: self._execute(t, kind, sess=sess, question=question,
                                           segs=segs, model_spec=model_spec, **kw),
            dup_key="", media_kind=media_kind)
        # 同步模式下不让它触发「完成通告」，避免与工具返回重复
        task.notified = True
        try:
            state, payload = await self._await_or_handoff(task, self.analysis_budget_sec)
        except asyncio.CancelledError:
            # 外层框架取消的是工具协程，不是后台任务。必须恢复通告，
            # 否则后台虽已完成，结果却永远没有交付入口。
            task.notified = False
            if task.state in ("done", "failed", "rejected", "cancelled"):
                self._spawn(self._notify_done(task),
                            name=f"vc_notice_recovery_{task.task_id}")
            raise
        if state == "handoff":
            # 超预算 / 被框架取消 → 已转后台，恢复通告（结果仍要交回）
            task.notified = False
            if task.state in ("done", "failed", "rejected"):
                await self._notify_done(task)
            return self._ack_handoff(task)
        if state == "done" and payload:
            return payload
        return self._sync_fail_text(payload)

    @staticmethod
    def _sync_fail_text(reason: str) -> str:
        """同步路径失败文案：区分「排队没排上」与「真失败」，别一律说失败"""
        reason = reason or "未知原因"
        if "排队" in reason or "仍未轮到" in reason:
            return (f"🕐 本次没有执行：{reason}\n"
                    "请把情况告诉用户（前面的还在处理），让他稍后再发一次。")
        return f"⚠️ 分析失败：{reason}\n请把原因转述给用户。"

    async def _execute(self, task: VideoTask, kind: str, sess=None, question: str = "",
                       segs=None, model_spec=None, **kw) -> str:
        """真正的执行体（跑在独立 Task 上；重活已在 video_processor 里离开事件循环）。"""
        task.progress = "正在解析视频来源"
        if kind == "followup":
            task.progress = "正在回答追问"
            task.session_id = sess.session_id if sess else ""
            if kw.get("need_frames"):
                return await self._followup(sess, question, model_spec, need_frames=True,
                                            frame_ranges=kw.get("frame_ranges"))
            return await self._followup(sess, question, model_spec)
        if kind == "segment":
            task.progress = "正在按时间段抽帧分析"
            task.session_id = sess.session_id if sess else ""
            if sess is not None and getattr(sess, "source", "") == "audio":
                # 音频会话没有拼图，不能走视频的抽帧路径
                task.progress = "正在按时间段分析音频"
                return await self._audio_analyze(sess.session_id, task.sid,
                                                 sess.source_url, question,
                                                 segments=segs, model_spec=model_spec)
            return await self._segment_analyze(sess, question, segs, model_spec)

        # first
        sess_id = kw.get("sess_id") or ""
        source_url = kw.get("source_url") or ""
        source_type = kw.get("source_type") or "local"
        bvid = kw.get("bvid") or ""
        deep = bool(kw.get("deep"))

        # 纯音频：不下载视频、不抽帧、不转写（模型自己听），走独立的最小链路
        if source_type == "audio" or (
                source_type == "local" and self._AUDIO_EXT_RE.search(source_url)
                and os.path.isfile(source_url) and not bvid):
            task.progress = "正在读取音频"
            task.session_id = sess_id
            return await self._audio_analyze(sess_id, task.sid, source_url,
                                             question, segments=segs,
                                             model_spec=model_spec)

        # 本地已有缓存就直接用（M1：避免同一视频下载两次）
        source_url, source_type, bvid = self._prefer_local(source_url, source_type, bvid,
                                                           task.sid)

        task.progress = "正在获取视频信息"
        if source_type == "bilibili" and self.bili_use_ai and not deep and not segs:
            try:
                info = await get_bili_info(bvid, self.bili_cookie)
                if info.get("title"):
                    task.title = str(info["title"])
                ai = await get_ai_summary(bvid, info["cid"], info.get("up_mid", 0), self.bili_cookie)
                if ai.get("has_summary"):
                    task.session_id = sess_id
                    task.progress = "已完成（B站AI总结）"
                    return self._build_ai_result(sess_id, task.sid, source_url, info, ai)
            except Exception as e:
                logger.info("[VC] B站AI降级: %s", e)
        elif source_type == "bilibili":
            # 即使不走 AI 总结，也先把真实标题拿到，通告里更好读。
            # ⚠️ 限时 8 秒：这只是锦上添花，B站接口慢时不能拖住整个分析流程
            try:
                info = await get_bili_info(bvid, self.bili_cookie,
                                           timeout=BILI_INFO_QUICK_TIMEOUT)
                if info.get("title"):
                    task.title = str(info["title"])
            except Exception:
                pass

        task.progress = "正在下载 / 抽帧 / 转写"
        task.session_id = sess_id
        # 注：bili_info 已在 get_bili_info 的 60s TTL 缓存里，_vision 再取是 0ms 命中，
        #     不额外加参数（保持 _vision 既有签名，测试桩/外部调用都兼容）
        return await self._vision(sess_id, task.sid, source_type, source_url, bvid,
                                  question or "请完整分析这段视频", segments=segs,
                                  model_spec=model_spec)

    def _prefer_local(self, source_url: str, source_type: str, bvid: str, sid: str):
        """若本地已有该视频缓存，直接复用本地文件（省一次完整下载）。

        M1：原先收视频时缓存到 other_cache_dir，分析时 process_video 又走 URL
        分支下一份 —— 同一个视频下载两次。

        ⚠️ 关键：**只对「非 B站」来源做这个替换**。
        B站来源一旦改成 local，`_vision` 就走不到 `stype == "bilibili"` 分支，
        会连带丢掉 **B站官方字幕（cid 也拿不到）、AI 总结、真实标题**。
        B站的「不重复下载」由 `download_bili_video` 自己处理
        （文件已存在且非空就直接返回，见 bili_dl.py:283），不需要在这里替换。
        """
        try:
            if source_type != "bilibili" and source_url.startswith(("http://", "https://")):
                # 只按完整来源身份复用；文件名仅用于展示，不能作为视频身份。
                for c in (self._cached_videos.get(sid) or [])[::-1]:
                    p = c.get("path") or ""
                    if c.get("source_url") == source_url and p and os.path.isfile(p):
                        logger.info("[VC] 复用会话缓存的视频: %s", os.path.basename(p))
                        return p, "local", bvid
                name = os.path.basename(source_url.split("?")[0]) or "video.mp4"
                safe = re.sub(r"[^\w.\-]+", "_", name.strip()) or "video.mp4"
                if not re.search(r"\.(mp4|mov|mkv|webm|avi|flv|m4v|ts|wmv)$", safe, re.I):
                    safe += ".mp4"
                hit = self._find_cached(safe, source_url)
                if hit:
                    logger.info("[VC] 复用已缓存的视频: %s", os.path.basename(hit))
                    return hit, "local", bvid
        except Exception as e:
            logger.debug("[VC] 本地复用检查失败: %s", e)
        return source_url, source_type, bvid

    # ── 模型组选择（支持按别名/模型名/组号指定） ──

    def _find_profile(self, spec):
        """按「别名 → 模型名 → 组号」找模型组；找不到返回 None。

        让 bot 能听懂「用 Agnes 抽帧分析这个」这类指令。
        spec 既可以是字符串（别名/模型名/组号），也可以已经是 ModelProfile 对象。
        """
        if spec is None:
            return None
        if isinstance(spec, ModelProfile):
            return spec
        s = str(spec).strip()
        if not s:
            return None
        if s.isdigit():
            for p in self._profiles:
                if str(p.group) == s:
                    return p
        low = s.lower()
        for p in self._profiles:                       # 别名精确
            if p.label and p.label.lower() == low:
                return p
        for p in self._profiles:                       # 模型名精确
            if p.name and p.name.lower() == low:
                return p
        for p in self._profiles:                       # 别名包含
            if p.label and low in p.label.lower():
                return p
        for p in self._profiles:                       # 模型名包含
            if p.name and low in p.name.lower():
                return p
        return None

    def _list_profiles_text(self) -> str:
        if not self._profiles:
            return "（没有启用任何模型组）"
        parts = []
        for p in sorted(self._profiles, key=lambda x: x.priority):
            tag = p.label or p.name or f"组{p.group}"
            parts.append(f"{tag}(组{p.group}/{p.mode})")
        return "、".join(parts)

    # ── 时间段参数解析 ──

    def _parse_segments(self, start_sec, end_sec, segments):
        """归一化时间段参数 → ([(s,e), ...] | None, 错误信息)

        segments 优先于 start_sec/end_sec；end_sec=0 表示到视频结尾。
        未指定时返回 (None, "")，由下游按全片处理。
        """
        raw = []
        if segments:
            items = segments
            if isinstance(segments, str):
                # 容错："10-30,100-130" / "10~30；100~130"
                items = []
                for part in re.split(r"[,;，；]", segments):
                    m = re.match(r"\s*([\d.]+)\s*[-~到至]\s*([\d.]+)\s*$", part)
                    if m: items.append((m.group(1), m.group(2)))
            if isinstance(items, (list, tuple)):
                for item in items:
                    try:
                        if isinstance(item, dict):
                            s = item.get("start", item.get("start_sec", item.get("from")))
                            e = item.get("end", item.get("end_sec", item.get("to")))
                        else:
                            s, e = item[0], item[1]
                        raw.append((float(s), float(e)))
                    except Exception:
                        continue
            if not raw:
                return None, "segments 已传入但无法解析；请使用 [[起秒,止秒],...] 或 10-30,100-130"
        elif start_sec or end_sec:
            try:
                raw.append((float(start_sec or 0), float(end_sec or 0)))
            except Exception:
                return None, "时间段参数格式不对（应为数字秒）"

        if not raw:
            return None, ""

        norm = []
        for s, e in raw:
            # N1：负数结束时间是笔误，不能悄悄当成「到结尾」
            if e < 0:
                return None, (f"时间段非法：结束时间 {e:.0f} 为负数。"
                              f"要去掉结束限制请传 0，而不是负数")
            s = max(0.0, s)
            if e == 0: e = 1e9        # 到结尾，稍后按视频时长截断
            if e <= s:
                return None, f"时间段非法：{s:.0f}~{e:.0f}（结束必须大于开始）"
            if e < 1e9 and (e - s) > MAX_SEGMENT_SEC:
                return None, (f"单段最长 {MAX_SEGMENT_SEC} 秒，请把 {s:.0f}~{e:.0f} "
                              f"拆成多段传 segments")
            norm.append((s, e))
        if len(norm) > MAX_SEGMENTS:
            return None, f"最多 {MAX_SEGMENTS} 段，当前 {len(norm)} 段"
        return norm, ""

    # ── B站AI总结 ──

    def _build_ai_result(self, sess_id, sid, url, info, ai):
        sess = VideoSession(sess_id, sid, "bilibili", url)
        sess.title = info.get("title", ""); sess.duration = info.get("duration", 0)
        sess.bvid = str(info.get("bvid", "") or ""); sess.cid = int(info.get("cid", 0) or 0)
        sess.bili_ai_summary = ai; self._register_session(sess, sid)
        s = ai.get("summary", "")
        outline = "\n".join(
            f"  [{_ts(o.get('timestamp',0))}] {o.get('title','')}\n" +
            "\n".join(f"    → [{_ts(p.get('timestamp',0))}] {p.get('content','')}"
                      for p in o.get("part_outline", []))
            for o in ai.get("outline", []))
        result = (f"🎬 {info.get('title','')}\n📌 session_id={sess_id}\n━━━\n"
                  f"⏱ {info.get('duration',0)}s | 🤖 B站AI总结\n━━━\n{s}\n")
        if outline: result += f"\n📑 大纲\n{outline}\n"
        result += f"\n━━━\n💡 追问用 session_id=\"{sess_id}\""
        sess.analysis = result; sess.analysis_model = "B站AI总结"; sess.analysis_mode = "AI_summary"
        sess.first_question = "请分析这个视频"
        sess.first_media_kind = "none"; sess.first_media_mode = "none"
        sess.doc_context = f"【视频资料】{info.get('title','')} | 时长: {info.get('duration',0)}s"
        return result

    # ── 视觉分析（非B站视频存到 other_cache_dir） ──

    def _reject_hint(self, result: dict) -> str:
        """把「拒绝处理」翻译成带**可操作建议**的文案。

        ⚠️ 这里用上了 `max_duration_auto`：当上限是「自动跟随模型组」时，
        用户看到「时长超上限」会不知道去哪调（他可能压根没设过这个值）。
        明确告诉他「这是自动跟随来的、去哪个模型组调」才有用。
        """
        err = str(result.get("error") or "无法处理")
        hint = ""
        if "时长" in err:
            if self.max_duration_auto:
                tops = sorted({p.max_video_sec for p in self._profiles}, reverse=True)
                hint = (f"\n💡 当前时长上限 {self.max_duration}s 是**自动跟随**"
                        f"（取已启用模型组里最大的 max_video_sec：{tops[:3]}）。"
                        f"想放宽就去「模型组 N → 最大视频时长」调大，"
                        f"或在「安全限制 → 最大视频时长」手填一个更大的值。")
            else:
                hint = (f"\n💡 时长上限 {self.max_duration}s 是你在「安全限制 → "
                        f"最大视频时长」手填的，改那里即可（填 0 = 自动跟随模型组）。")
        elif "过大" in err:
            hint = (f"\n💡 大小上限 {self.max_file_mb}MB 可在"
                    f"「安全限制 → 最大视频文件大小」调整。")
        return f"⚠️ {err}{hint}"

    # ── 纯音频分析（音视频理解的「音频」半边） ──

    @staticmethod
    def _audio_reject_hint(result: dict, max_mb: int, max_sec: int) -> str:
        err = str(result.get("error") or "无法处理")
        if "过大" in err:
            return f"⚠️ {err}\n💡 大小上限 {max_mb}MB 可在「安全限制 → 最大音频大小」调整。"
        if "时长" in err:
            return f"⚠️ {err}\n💡 时长上限 {max_sec}s 可在「安全限制 → 最大音频时长」调整。"
        return f"⚠️ {err}"

    async def _audio_analyze(self, sess_id, sid, path, question, segments=None,
                             model_spec=None):
        """纯音频分析：探测 → （必要时压缩）→ 交给能听音频的模型组。

        与视频链路的同构点：会话、时间段、并发闸、软预算、结果文案都复用；
        不同点：没有抽帧/拼图/ASR 转写（模型自己听），所以只有 native 一条路。
        """
        if not self._profiles:
            raise VideoAnalysisError("未配置模型")
        if not path or not os.path.isfile(path):
            raise VideoAnalysisError(f"音频文件不存在: {path}")

        probe = await probe_audio(path, max_file_mb=self.max_audio_mb,
                                  max_duration_sec=self.max_audio_duration)
        if probe.get("status") == "rejected":
            raise VideoAnalysisError(self._audio_reject_hint(
                probe, self.max_audio_mb, self.max_audio_duration))
        if probe.get("status") != "ok":
            raise VideoAnalysisError(f"音频处理失败：{probe.get('error')}")
        duration = float(probe.get("duration") or 0)
        # 上限按「真正发给模型的那份」判定：多段拼接后可能比原文件大，
        # 所以这里只拦明显过大的原文件，其余交给下面的体积保护压缩。
        if self.max_audio_mb > 0 and float(probe.get("file_size_mb") or 0) > self.max_audio_mb:
            raise VideoAnalysisError(self._audio_reject_hint(
                {"error": f"音频文件过大 ({float(probe.get('file_size_mb') or 0):.1f}MB > "
                          f"{self.max_audio_mb}MB 限制)"},
                self.max_audio_mb, self.max_audio_duration))
        # 时间段：按真实时长截断（与视频同一套归一化）
        real = []
        for s, e in (normalize_segments(segments, duration) if segments else []):
            e2 = min(e, duration)
            if e2 - s >= 0.05:
                real.append((s, e2))
        if segments and not real:
            raise VideoAnalysisError(f"时间段超出音频时长（音频共 {duration:.1f}s）")

        profile = model_spec or select_model(self._profiles, duration, self.default_model)
        if not profile:
            raise VideoAnalysisError("无合适模型")

        work = os.path.join(self.other_cache_dir,
                            f"audio_{sess_id}_{uuid.uuid4().hex[:6]}")
        os.makedirs(work, exist_ok=True)
        try:
            send_path = path
            if real:
                # 音频没有关键帧，必须重编码才能切准；多段拼成一段先后顺序的片段
                pieces = []
                for i, (s, e) in enumerate(real):
                    dst = os.path.join(work, f"clip_{i}.m4a")
                    await clip_audio(path, dst, s, e)
                    pieces.append(dst)
                if len(pieces) == 1:
                    send_path = pieces[0]
                else:
                    send_path = await concat_audio(pieces, os.path.join(work, "clips.m4a"))
            # 体积保护：超过上传/内联上限就先压（64k 单声道足够听清内容）
            if os.path.getsize(send_path) > 8 * 1024 * 1024:
                small = os.path.join(work, "small.m4a")
                try:
                    send_path = await compress_audio(send_path, small, bitrate="64k")
                except Exception as e:
                    logger.warning("[VC] 音频压缩失败，按原文件发送: %s", e)
            # 压完仍超过原生上限 → 明确失败（绝不静默发一个被截断/假成功的请求）
            final_mb = os.path.getsize(send_path) / (1024 * 1024)
            if final_mb > AUDIO_MAX_MB:
                raise VideoAnalysisError(
                    f"音频处理后仍有 {final_mb:.1f}MB，超过模型原生上限 {AUDIO_MAX_MB}MB；"
                    f"可用 start_sec/end_sec 只分析其中一段")

            meta = build_audio_meta(duration=duration,
                                    channels=int(probe.get("channels") or 0),
                                    sample_rate=int(probe.get("sample_rate") or 0),
                                    file_size_mb=float(probe.get("file_size_mb") or 0))
            prompt = self.audio_default_prompt
            range_line = self._range_line(real, duration)
            try:
                analysis = await analyze_audio_native(
                    profile, send_path, f"{meta}\n\n{question or '请分析这段音频'}",
                    prompt, duration=duration)
            except Exception as e:
                raise VideoAnalysisError(
                    f"AI分析失败（{profile.label or profile.name}: "
                    f"{type(e).__name__}: {str(e)[:200]}）") from e
        finally:
            await asyncio.to_thread(shutil.rmtree, work, ignore_errors=True)

        sess = VideoSession(sess_id, sid, "audio", path) if sess_id not in self._sessions \
            else self._sessions[sess_id]
        sess.duration = duration
        sess.analysis = analysis
        sess.analysis_model = f"{profile.name} (audio)"
        sess.analysis_mode = "native_audio"
        sess.first_question = (question or "").strip() or "请分析这段音频"
        sess.first_media_kind = "audio"; sess.first_media_mode = "audio"
        sess.doc_context = meta if isinstance(meta, str) else ""
        sess.model_tag = profile.label or str(profile.group)
        self._register_session(sess, sid)
        return (f"🎧 音频分析完成\n📌 session_id={sess_id}\n━━━\n"
                f"{range_line}"
                f"⏱ {duration:.1f}s | 📦 {float(probe.get('file_size_mb') or 0):.1f}MB\n"
                f"🤖 {sess.analysis_model}\n━━━\n{analysis}\n━━━\n"
                f"💡 追问用 session_id=\"{sess_id}\"")

    async def _vision(self, sess_id, sid, stype, surl, bvid, question,
                      segments=None, model_spec=None, info=None):
        if not self._profiles:
            raise VideoAnalysisError("未配置模型")

        is_bili = bool(stype == "bilibili" and bvid)
        bili_info = dict(info) if isinstance(info, dict) else {}
        if is_bili and not bili_info:
            try:
                bili_info = await get_bili_info(bvid, self.bili_cookie,
                                                timeout=BILI_INFO_QUICK_TIMEOUT) or {}
            except Exception:
                bili_info = {}

        # 选模型用的时长：指定片段时用片段总长，否则用视频真实时长（info 已缓存，不重复打接口）
        duration_hint = self.max_duration
        if segments:
            duration_hint = sum(e - s for s, e in segments)
        elif is_bili:
            duration_hint = float(bili_info.get("duration") or 0) or self.max_duration
        elif stype == "local" and os.path.isfile(surl):
            try:
                duration_hint = float((await get_video_info_async(surl)).get("duration") or 0) \
                    or self.max_duration
            except Exception:
                pass
        profile = model_spec or select_model(self._profiles, duration_hint, self.default_model)
        if not profile:
            raise VideoAnalysisError("无合适模型")

        # N5：work 目录带会话+随机后缀，避免同会话并发任务写同一个目录互相踩
        _wsuf = uuid.uuid4().hex[:6]
        base_dir = self.bili_cache_dir if is_bili else self.other_cache_dir
        os.makedirs(base_dir, exist_ok=True)
        work = os.path.join(base_dir, f"analysis_{sess_id}_{_wsuf}")
        os.makedirs(work, exist_ok=True)

        def _cid() -> int:
            """B站 cid（可能由下载阶段补全；拿不到就现查一次——有 TTL 缓存）。"""
            if not is_bili:
                return 0
            try:
                c = int((bili_info or {}).get("cid") or 0)
            except (TypeError, ValueError):
                c = 0
            return c

        # native 懒抽帧：首次分析不抽帧（降级 / 追问时按需补，省 7~19s）
        want_grids = (profile.mode != "native") or (not self.native_lazy_frames) or bool(segments)
        state = {"path": ""}

        async def _ensure_video() -> str:
            """拿到本地视频文件（B站：并行 Range 下载；本地/QQ：已缓存路径）。"""
            if state["path"]:
                return state["path"]
            if is_bili:
                # 同一个 BV 号的文件名是固定的（{bvid}.mp4），并发任务若同时下载
                # 会写同一个文件 → 用按 bvid 的锁串行化（不同视频之间仍可并行）
                async with self._session_lock(f"bili:{bvid}"):
                    p, inf = await download_bili_video(
                        bvid, self.bili_cache_dir, info=bili_info or None,
                        cookie=self.bili_cookie, timeout=self.dl_timeout,
                        max_seconds=self.max_duration, quality=self.bili_download_quality,
                        parallel_parts=self.bili_download_parallel_parts)
                if inf:
                    for k, v in inf.items():
                        bili_info.setdefault(k, v)
                state["path"] = p
                return p
            state["path"] = surl
            return surl

        async def _media():
            try:
                path = await _ensure_video()
            except Exception as e:
                raise VideoAnalysisError(f"下载失败：{e}") from e
            # frames：默认不压缩（拼图单元只有 320px 宽，压缩零收益还降画质）
            # native：≤ native_base64_max_mb 不压（直接 base64），超过才压
            skip_comp = (profile.mode != "native") and (not self.compress_before_frames)
            under_mb = self.native_base64_max_mb if profile.mode == "native" else 0
            res = await process_video(
                path, work_dir=work,
                max_file_mb=self.max_file_mb, max_duration_sec=self.max_duration,
                download_timeout=self.dl_timeout,
                target_frames=self.target_frames, scene_threshold=self.scene_threshold,
                max_per_grid=self.max_per_grid, grid_cols=self.grid_cols,
                cell_width=self.cell_width, cell_ratio=self.cell_ratio,
                segments=[[s, e] for s, e in segments] if segments else None,
                skip_compress=bool(segments) or skip_comp,
                skip_compress_if_under_mb=under_mb,
                make_grids=want_grids, scene_detect=self.scene_detect)
            if res["status"] == "rejected":
                raise VideoAnalysisError(self._reject_hint(res))
            if res["status"] == "error":
                raise VideoAnalysisError(f"处理失败：{res['error']}")
            res["source_path"] = path
            return res

        async def _transcript():
            try:
                if is_bili:
                    cid = _cid()
                    if not cid:
                        try:
                            inf2 = await get_bili_info(bvid, self.bili_cookie,
                                                       timeout=BILI_INFO_QUICK_TIMEOUT)
                            if inf2:
                                bili_info.update(inf2)
                                cid = int(inf2.get("cid") or 0)
                        except Exception:
                            pass
                    return await self._bili_transcript(bvid, cid,
                                                       skip_asr=profile.native_audio)
                return await self._get_transcript(surl, self.audio_wait_sec,
                                                  skip_asr=profile.native_audio)
            except Exception as e:
                logger.info("[VC] 转写失败（忽略，不影响分析）: %s", e)
                return {}

        # 媒体准备 ∥ 转写（原来串行）
        media_task = asyncio.ensure_future(_media())
        tr_task = asyncio.ensure_future(_transcript())
        try:
            result = await media_task
        except BaseException:
            tr_task.cancel()
            try:
                await tr_task
            except (asyncio.CancelledError, Exception):
                pass
            await asyncio.to_thread(shutil.rmtree, work, True)
            raise
        tr = await tr_task

        sess = VideoSession(sess_id, sid, stype, surl) if sess_id not in self._sessions else self._sessions[sess_id]
        sess.compressed_path = result.get("compressed_path", "")
        sess.duration = result.get("duration", 0)
        sess.grids_base64 = result.get("grids_base64", [])
        sess.scene_count = result.get("scene_count", 0); sess.total_frames = result.get("total_frames", 0)
        sess.timestamps = result.get("timestamps", [])
        sess.file_size_mb = result.get("file_size_mb", 0); sess.compressed_size_mb = result.get("compressed_size_mb", 0)
        sess.bvid = bvid if is_bili else ""
        sess.cid = _cid()
        # 转写复用的文件：本地文件直接用；URL 来源（已下载到 work）用 compressed_path
        sess.transcript_ref = "" if is_bili else (
            surl if os.path.isfile(surl) else (result.get("compressed_path") or surl))

        real_segs = [(s, e) for s, e in (result.get("segments") or [])]
        tr = tr or {}
        tdoc = tr.get("doc", "") or ""
        # M5：指定时间段分析时，只带该段字幕
        if real_segs:
            tdoc = self._clip_transcript(tr, real_segs)
        try:
            analysis, label, downgrade_note, host_url = await self._analyze_result(
                profile, result, real_segs, question, work, transcript_doc=tdoc,
                bili_bvid=bvid if is_bili else "",
                bili_cid=_cid())
        except BaseException:
            await asyncio.to_thread(shutil.rmtree, work, True)
            raise
        # 把压缩视频移出 work 后清理 work（帧/中间产物不再需要；追问用 compressed_path）
        try:
            cp = sess.compressed_path
            if cp and os.path.isfile(cp) and os.path.abspath(cp).startswith(os.path.abspath(work) + os.sep):
                ext = os.path.splitext(cp)[1] or ".mp4"
                dst = os.path.join(os.path.dirname(work), f"v_{sess.session_id}{ext}")
                os.replace(cp, dst)
                if sess.transcript_ref == cp:
                    sess.transcript_ref = dst
                sess.compressed_path = dst
            await asyncio.to_thread(shutil.rmtree, work, True)
        except Exception:
            pass
        sess.analysis = analysis; sess.analysis_model = label; sess.analysis_mode = profile.mode
        sess.first_question = (question or "").strip() or "请完整分析这段视频"
        sess.history = []           # 新一轮首轮分析 = 新的对话（旧的追问轮次不再进 messages）
        # 首轮媒体类型 + 传输方式（追问重放首轮时按原样重建）
        if profile.mode != "native" or "→frames" in (label or ""):
            sess.first_media_kind = "frames"; sess.first_media_mode = "frames"
        else:
            sess.first_media_kind = "native"
            if "base64" in (label or ""):
                sess.first_media_mode = "base64"
            elif "B站直链" in (label or ""):
                sess.first_media_mode = "direct"
            elif "native URL" in (label or ""):
                sess.first_media_mode = "upload"
            else:
                sess.first_media_mode = "base64"
        # 首轮就指定了片段（不是全片）：当轮发的媒体是「该段拼图」，重放按 frames 走
        try:
            if real_segs and not (len(real_segs) == 1 and real_segs[0][0] <= 0.5
                                  and real_segs[0][1] >= float(result.get("duration") or 0) - 0.5):
                if sess.grids_base64:
                    sess.first_media_kind = "frames"; sess.first_media_mode = "frames"
        except Exception:
            pass
        sess.model_tag = profile.label or str(profile.group)   # 记住，供追问沿用
        if host_url:
            sess.host_url = host_url
        if tdoc:
            sess.transcript_doc = tdoc
        # 只有真正拿到分析结果才登记新会话，失败不能留下“已有分析”的空壳。
        self._register_session(sess, sid)

        range_line = self._range_line(real_segs, result.get("duration", 0))
        link_line = self._link_line(host_url)
        if result.get("total_frames"):
            frames_line = (f"🖼 {result['total_frames']}帧/{result['grid_count']}张/"
                           f"{result['scene_count']}场景\n")
        else:
            frames_line = "🖼 原生视频直传（未抽帧，降级/追问时按需补）\n"
        return (f"🎬 视频分析完成\n📌 session_id={sess_id}\n━━━\n"
                f"{range_line}"
                f"⏱ {result['duration']:.1f}s | 📐 {result.get('width','?')}×{result.get('height','?')}\n"
                f"📦 {result['file_size_mb']:.1f}MB→{result['compressed_size_mb']:.1f}MB\n"
                f"{frames_line}"
                f"🤖 {label}\n{link_line}━━━\n{analysis}{downgrade_note}\n━━━\n"
                f"💡 追问用 session_id=\"{sess_id}\"")

    @staticmethod
    def _direct_ttl_text(url: str) -> str:
        """从 B 站直链里解析签名，算出剩余有效期。

        N2：B 站直链的签名参数不止 deadline（还有 w_rid / expired / ts 等变体），
        原先只认 deadline，认不出就笼统说「带签名」，信息量太低。
        这里多认几种常见形式；确实认不出就如实说明「无法判断剩余时间」。
        """
        u = url or ""
        ts = None
        m = re.search(r"[?&]deadline=(\d+)", u)          # 最常见
        if m:
            ts = m.group(1)
        if ts is None:
            m = re.search(r"[?&](?:expired|expires|expire|expire_at|ts)=(\d{9,})", u)
            if m:
                ts = m.group(1)
        if ts is None:
            return "⚠️ 带签名（无法判断剩余时间，建议现取现用）"
        try:
            remain = int(ts) - int(time.time())
        except Exception:
            return "⚠️ 带签名（无法判断剩余时间，建议现取现用）"
        if remain <= 0:
            return "⚠️ 可能已失效"
        if remain >= 3600:
            return f"约 {remain // 3600} 小时后失效"
        if remain >= 60:
            return f"约 {remain // 60} 分钟后失效"
        return f"约 {remain} 秒后失效"

    def _link_line(self, host_url: str) -> str:
        """给 bot 的链接提示。

        - 上传到文件中转的链接：可分享、可长期引用
        - B 站 temporary 直链：**带签名的时效链接**，只能现拉现用；
          访问多少次都无法延长，想要长期分享得改用 send_video（发视频到QQ）。
        """
        if not host_url:
            return ""
        if "bilivideo" in host_url or "deadline=" in host_url:
            return (f"🔗 视频直链(B站临时): {host_url}\n"
                    f"   ⚠️ 带签名，{self._direct_ttl_text(host_url)}；"
                    f"只能现取现用（反复访问**不会**延长有效期）。"
                    f"需要长期分享请改用 send_video 把视频发到QQ，"
                    f"或重新调用 analyze_video 取一条新链\n")
        return f"🔗 视频直链: {host_url}（临时公开链接，可直接分享或后续引用）\n"

    # ── 时间段分析（复用已下载的视频） ──

    def _clip_transcript(self, tr: dict, segs) -> str:
        """只保留指定时间段的转写（时间段分析用，避免整片字幕干扰）"""
        if not tr:
            return ""
        doc = tr.get("doc", "") or ""
        if not doc or not segs:
            return doc
        ranges = [(float(s), float(e)) for s, e in segs if float(e) > float(s)]

        def _overlaps(start, end):
            return any(end > s and start < e for s, e in ranges)

        # 每个转写段最多出现一次，但必须只与“某一个目标段”重叠；
        # 不能用 min(start) ~ max(end) 把多段之间的内容也包进来。
        subs = [g for g in (tr.get("segments") or [])
                if _overlaps(float(g.get("start") or 0), float(g.get("end") or 0))]
        speech = []
        for r in (tr.get("speech") or []):
            if len(r) < 2:
                continue
            for s, e in ranges:
                start, end = max(float(r[0]), s), min(float(r[1]), e)
                if end - start >= 0.05:
                    speech.append((start, end))
        speech.sort()
        merged = []
        for start, end in speech:
            if merged and start <= merged[-1][1] + 0.01:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        if not subs and not merged:
            return ""
        header = doc.splitlines()[0] if doc.splitlines() else None
        total = sum(max(0.0, e - s) for s, e in ranges)
        return build_timeline_doc(subs, merged, total, header=header)

    def _range_line(self, segs, duration: float) -> str:
        """结果头部的分析范围标注"""
        if not segs or (len(segs) == 1 and segs[0][0] <= 0.05 and segs[0][1] >= duration - 0.5):
            return ""
        if len(segs) == 1:
            return f"🔍 分析范围: {_ts(segs[0][0])} - {_ts(segs[0][1])}\n"
        return ("🔍 分析范围: " + str(len(segs)) + " 段 " +
                " ".join(f"[{_ts(s)}-{_ts(e)}]" for s, e in segs) + "\n")

    async def _analyze_result(self, profile, result, segs, question, work,
                              transcript_doc: str = "", bili_bvid: str = "",
                              bili_cid: int = 0):
        """按 模式 + 段数 选择分析路径，返回 (analysis, label, note, host_url)。

        - native + 单段 → 秒切该段片段（含音频）传给模型
        - 其他（frames / native 多段）→ 拼图帧模式
        - native 传输顺序：base64(≤上限) → 公网直连(B站直链) → 上传 URL → 压缩后再 base64
        - native 全失败自动降级 frames（懒抽帧的会话会现算拼图）
        - transcript_doc：语音转写时间轴，两种模式都会带上
        """
        # 转写拼在提示词之后、问题之前：模型既看到画面，也知道"说了什么、什么时候说的"
        ask_prompt = self.default_prompt
        if transcript_doc:
            ask_prompt = f"{self.default_prompt}\n\n{transcript_doc}"
        multi = len(segs) > 1
        src_for_native = result.get("compressed_path") or ""
        dur = float(result.get("duration", 0) or 0)
        # 全片（未指定时间段）还是指定区间？全片直接用压缩后的整段视频，不做秒切
        is_full = (not segs) or (len(segs) == 1
                                 and segs[0][0] <= 0.5
                                 and segs[0][1] >= result.get("duration", 0) - 0.5)

        async def _native_payload():
            """返回 (视频路径, 附加说明)。全片=压缩后的完整视频；单段=秒切片段。"""
            if is_full:
                return src_for_native, ""
            s, e = segs[0]
            clip_path = os.path.join(work, "clip.mp4")
            clip_path, real_dur, actual_start = await clip_video(src_for_native, clip_path, s, e)
            clip_note = (f"\n（秒切对齐关键帧，实际片段约 {_ts(actual_start)} - "
                         f"{_ts(actual_start + real_dur)}）") if abs(actual_start - s) > 0.3 else ""
            return clip_path, clip_note

        async def _upload_or_none(path: str):
            """尝试把视频换成公开链接；未启用/超限/失败都返回 None"""
            if not self.upload_enabled:
                return None
            try:
                size_mb = os.path.getsize(path) / (1024 * 1024)
                if size_mb > self.upload_max_mb:
                    logger.info("[VC] 文件 %.1fMB 超过上传上限 %dMB，改用 base64",
                                size_mb, self.upload_max_mb)
                    return None
                st = os.stat(path)
                key = f"{path}:{st.st_size}:{st.st_mtime_ns}"
                if key in self._upload_cache:
                    url = self._upload_cache.pop(key)
                    self._upload_cache[key] = url  # LRU：命中后移到最新位置
                    return url
                t0 = time.time()
                url, used_host = await upload_to_any(path, self.upload_hosts,
                                                     timeout=self.upload_timeout,
                                                     keep_name=self.upload_keep_name,
                                                     use_proxy=self.upload_use_proxy)
                self._upload_cache[key] = url
                while len(self._upload_cache) > 128:
                    self._upload_cache.pop(next(iter(self._upload_cache)))
                logger.info("[VC] 视频已上传（%.1fMB, %.1fs, %s）→ %s",
                            size_mb, time.time() - t0, used_host, url)
                return url
            except UploadError as e:
                logger.warning("[VC] 上传失败: %s", e)
                return None
            except Exception as e:
                logger.warning("[VC] 上传异常: %s", e)
                return None

        async def _native_call():
            vpath, clip_note = await _native_payload()
            try:
                size_mb = os.path.getsize(vpath) / (1024 * 1024)
            except OSError as e:
                raise RuntimeError(f"视频文件不可读: {e}") from e
            limit_mb = float(self.native_base64_max_mb or 20)
            last_err = None

            async def _try(video_url, tag):
                ans = await analyze_native(profile, vpath, question, ask_prompt,
                                           video_url=video_url, duration=dur)
                return ans, clip_note, (tag + ("" if is_full else " 片段")), (video_url or "")

            # ① base64（≤ 上限；实测最快）
            if size_mb <= limit_mb:
                try:
                    return await _try(None, "native base64")
                except Exception as e:
                    last_err = e
                    logger.info("[VC] native base64 失败（%.1fMB）: %s",
                                size_mb, str(e)[:200])

            # ② 公网直连（B站直链；不下载不压缩，免上传）
            if self.bili_direct_url and bili_bvid and is_full:
                try:
                    direct, _q, _ms = await get_bili_direct_url(
                        bili_bvid, bili_cid, self.bili_cookie, self.dl_timeout)
                    ans, cn, tag, url = await _try(direct, "native B站直链")
                    logger.info("[VC] B站视频走直链交给模型")
                    return ans, cn, tag, url
                except Exception as e:
                    last_err = e
                    logger.info("[VC] B站直链失败: %s", str(e)[:200])

            # ③ 上传 URL（litterbox；仅 ≤ 上限时——网关对 >20MB 的 URL 同样拒）
            url = ""
            if size_mb <= limit_mb:
                url = await _upload_or_none(vpath)
            if url:
                try:
                    return await _try(url, "native URL")
                except Exception as e:
                    last_err = e
                    logger.info("[VC] native URL 失败: %s", str(e)[:200])

            # ④ 仍超上限（压缩失败/被跳过）→ 压到 ≤ 上限再 base64
            if size_mb > limit_mb:
                try:
                    small = os.path.join(work, "native_small.mp4")
                    t0 = time.time()
                    await compress_video(vpath, small, max_width=720, crf=30)
                    new_mb = os.path.getsize(small) / (1024 * 1024)
                    logger.info("[VC] 压缩后再内联 %.1fMB → %.1fMB（%.1fs）",
                                size_mb, new_mb, time.time() - t0)
                    if new_mb <= limit_mb:
                        ans = await analyze_native(profile, small, question, ask_prompt,
                                                   video_url=None, duration=dur)
                        return ans, clip_note, "native base64" + ("" if is_full else " 片段"), ""
                    last_err = last_err or RuntimeError(
                        f"视频压缩后仍 {new_mb:.1f}MB > 内联上限 {limit_mb:.0f}MB")
                except Exception as e:
                    last_err = e
                    logger.warning("[VC] 内联回退压缩失败: %s", e)
            raise last_err or RuntimeError("native 调用失败")

        async def _ensure_grids() -> bool:
            """native 懒抽帧的会话：降级到 frames 时按需补算拼图。"""
            if result.get("grids_base64"):
                return True
            vp = result.get("compressed_path") or ""
            if not vp or not os.path.isfile(vp):
                return False
            try:
                r2 = await process_video(
                    vp, work_dir=work,
                    max_file_mb=max(self.max_file_mb, 4096),
                    max_duration_sec=max(self.max_duration, int(dur) + 1),
                    download_timeout=self.dl_timeout,
                    target_frames=self.target_frames, scene_threshold=self.scene_threshold,
                    max_per_grid=self.max_per_grid, grid_cols=self.grid_cols,
                    cell_width=self.cell_width, cell_ratio=self.cell_ratio,
                    segments=[[s, e] for s, e in segs] if segs else None,
                    skip_compress=True, make_grids=True, scene_detect=self.scene_detect)
            except Exception as e:
                logger.info("[VC] 补算拼图失败: %s", e)
                return False
            if r2.get("status") != "ok" or not r2.get("grids_base64"):
                return False
            for k in ("grids_base64", "grid_count", "scene_count",
                      "total_frames", "timestamps"):
                result[k] = r2.get(k)
            return True

        def _meta_now() -> str:
            return build_meta(result["duration"], result["total_frames"],
                              result["grid_count"], result["scene_count"],
                              result.get("timestamps", []))

        # native（全片或单段都走；多段走帧模式）
        if profile.mode == "native" and not multi:
            try:
                analysis, clip_note, tag, url = await _native_call()
                return analysis, f"{profile.name} ({tag})", clip_note, url
            except Exception as e:
                logger.warning("[VC] native 模式失败，降级帧模式: %s", e)
                if not await _ensure_grids():
                    raise VideoAnalysisError(
                        f"AI分析失败（native: {type(e).__name__}: {e}）") from e
                try:
                    analysis = await analyze_frames(profile, result["grids_base64"],
                                                    _meta_now(), question, ask_prompt)
                    return (analysis, f"{profile.name} (native→frames)",
                            f"\n（原生视频模式失败，已降级为帧模式：{str(e)[:120]}）", None)
                except Exception as e2:
                    logger.error("[VC] LLM失败: %s", e2)
                    raise VideoAnalysisError(
                        f"AI分析失败（native: {type(e).__name__} / frames: {type(e2).__name__}）") from e2

        # frames 路径（含 native 多段：一次请求覆盖所有段）
        if not result.get("grids_base64"):
            await _ensure_grids()
        if not result.get("grids_base64"):
            raise VideoAnalysisError("未能提取有效视频画面，无法进行帧分析")
        try:
            analysis = await analyze_frames(profile, result["grids_base64"], _meta_now(),
                                            question, ask_prompt)
            label = f"{profile.name} (frames" + (" 多段)" if multi else ")")
            note = "\n（多段分析走帧模式：一次请求覆盖所有段）" if (multi and profile.mode == "native") else ""
            return analysis, label, note, None
        except Exception as e:
            logger.error("[VC] LLM失败: %s", e)
            raise VideoAnalysisError(f"AI分析失败（frames: {type(e).__name__}: {e}）") from e

    async def _segment_analyze(self, sess, question, segs, model_spec=None):
        """对已有 session 的视频做指定时间段分析（用本地文件，不重新下载）"""
        path = sess.compressed_path
        if not path or not os.path.isfile(path):
            raise VideoAnalysisError("本地视频文件已失效（可能被缓存清理），请重新发送或重新分析该视频")
        if not self._profiles:
            raise VideoAnalysisError("未配置模型")

        # 按视频实际时长截断
        real = []
        for s, e in segs:
            e2 = min(e, sess.duration) if sess.duration else e
            if e2 - s >= 0.05:
                real.append((s, e2))
        if not real:
            raise VideoAnalysisError(f"时间段超出视频时长（视频共 {sess.duration:.1f}s）")
        total = sum(e - s for s, e in real)
        spec = model_spec or sess.model_tag               # 同样沿用会话的模型
        profile = (self._find_profile(spec) if spec else None) \
            or select_model(self._profiles, total, self.default_model) \
            or self._profiles[0]
        if model_spec:
            sess.model_tag = profile.label or str(profile.group)

        # N5 + M4：work 目录带随机后缀，且同一会话的「同一视频」分析串行化，
        #          避免两个并发时间段分析写同一个目录互相踩。
        work = os.path.join(os.path.dirname(path),
                            f"seg_{int(time.time()*1000) % 10**9}_{uuid.uuid4().hex[:6]}")
        os.makedirs(work, exist_ok=True)
        async with self._session_lock(f"{sess.session_id}:segment"):
            result = await process_video(
                path, work_dir=work,
                max_file_mb=max(self.max_file_mb, 4096),
                max_duration_sec=max(self.max_duration, int(sess.duration) + 1),
                download_timeout=self.dl_timeout,
                target_frames=self.target_frames, scene_threshold=self.scene_threshold,
                max_per_grid=self.max_per_grid, grid_cols=self.grid_cols,
                cell_width=self.cell_width, cell_ratio=self.cell_ratio,
                segments=[[s, e] for s, e in real], skip_compress=True,
                scene_detect=self.scene_detect)
        try:
            if result["status"] != "ok":
                raise VideoAnalysisError(f"处理失败：{result.get('error', result['status'])}")

            # 转写：优先复用首次分析的转写（bvid+cid / transcript_ref），避免因文件不同重跑 ASR
            tr = await self._transcript_for_session(sess, skip_asr=profile.native_audio)
            analysis, label, note, host_url = await self._analyze_result(
                profile, result, real, question, work,
                transcript_doc=self._clip_transcript(tr, real))
            sess.add_turn(question or "(时间段分析)", analysis)
            if host_url:
                sess.host_url = host_url
            range_line = self._range_line(real, sess.duration)
            link_line = self._link_line(host_url)
            return (f"🎬 时间段分析完成\n📌 session_id={sess.session_id}\n━━━\n"
                    f"{range_line}"
                    f"🖼 {result['total_frames']}帧/{result['grid_count']}张\n"
                    f"🤖 {label}\n{link_line}━━━\n{analysis}{note}\n━━━\n"
                    f"💡 继续追问用 session_id=\"{sess.session_id}\"")
        finally:
            await asyncio.to_thread(shutil.rmtree, work, True)

    async def _ensure_session_grids(self, sess) -> bool:
        """native 懒抽帧的会话：追问需要画面时按需补算拼图（一次，之后复用）。"""
        if sess.grids_base64:
            return True
        path = sess.compressed_path if (sess.compressed_path
                                        and os.path.isfile(sess.compressed_path)) else ""
        if not path and getattr(sess, "bvid", ""):
            try:
                # 与 _vision / _send_video_by_bvid 共用同一把 BV 锁（防并发写同一缓存文件）
                async with self._session_lock(f"bili:{sess.bvid}"):
                    path, _inf = await download_bili_video(
                        sess.bvid, self.bili_cache_dir, cookie=self.bili_cookie,
                        timeout=self.dl_timeout, max_seconds=self.max_duration,
                        quality=self.bili_download_quality,
                        parallel_parts=self.bili_download_parallel_parts)
            except Exception as e:
                logger.info("[VC] 追问补算拼图：重新下载失败 %s", e)
                return False
        if not path:
            return False
        sess.compressed_path = path          # 记下来（后续 need_frames+时间段 补帧要用本地文件）
        work = os.path.join(os.path.dirname(path), f"fup_{uuid.uuid4().hex[:6]}")
        os.makedirs(work, exist_ok=True)
        try:
            r = await process_video(
                path, work_dir=work,
                max_file_mb=max(self.max_file_mb, 4096),
                max_duration_sec=max(self.max_duration, int(sess.duration) + 1),
                download_timeout=self.dl_timeout,
                target_frames=self.target_frames, scene_threshold=self.scene_threshold,
                max_per_grid=self.max_per_grid, grid_cols=self.grid_cols,
                cell_width=self.cell_width, cell_ratio=self.cell_ratio,
                skip_compress=True, make_grids=True, scene_detect=self.scene_detect)
            if r.get("status") != "ok" or not r.get("grids_base64"):
                return False
            sess.grids_base64 = r["grids_base64"]
            sess.total_frames = r.get("total_frames", 0)
            sess.scene_count = r.get("scene_count", 0)
            sess.timestamps = r.get("timestamps", [])
            logger.info("[VC] 追问按需补算拼图：%d 帧/%d 张（native 懒抽帧会话）",
                        sess.total_frames, len(sess.grids_base64))
            return True
        except Exception as e:
            logger.info("[VC] 追问补算拼图失败: %s", e)
            return False
        finally:
            await asyncio.to_thread(shutil.rmtree, work, True)

    # ── 会话级追问（多轮的 messages：首轮媒体原样重放 + 历史问答） ──

    def _first_turn_text(self, sess) -> str:
        """首轮分析发给模型的文字（default_prompt + 转写 + 首轮问题）——重放时原样复现。"""
        ask = self.default_prompt
        td = (sess.transcript_doc or "").strip()
        if td:
            ask = f"{ask}\n\n{td}"
        fq = (getattr(sess, "first_question", "") or "").strip() or "请完整分析这段视频"
        return f"{ask}\n\n{fq}"

    async def _first_video_url(self, sess, profile=None) -> str:
        """按首轮实际传输方式重建 native 会话的视频素材（失败按 fallback 链兜底）。

        first_media_mode: base64 / direct(B站直链) / upload(上传链接)
        官方 Gemini 原生接口只吃内联（inline_data），URL 会被拒 → 优先 base64。
        """
        mode = (getattr(sess, "first_media_mode", "") or "base64").lower()
        if profile is not None and _is_official_gemini(profile):
            mode = "base64"

        async def _direct():
            if not (getattr(sess, "bvid", "") and self.bili_direct_url):
                return ""
            u, _q, _ms = await get_bili_direct_url(sess.bvid, sess.cid,
                                                   self.bili_cookie, self.dl_timeout)
            return u or ""

        def _upload():
            return (sess.host_url or "").strip()

        async def _base64():
            p = sess.compressed_path or ""
            if not p or not os.path.isfile(p):
                return ""
            if os.path.getsize(p) / (1024 * 1024) > float(self.native_base64_max_mb or 20):
                return ""
            b64 = await asyncio.to_thread(_b64_file, p)
            return "data:video/mp4;base64," + b64

        order = {
            "direct": [_direct, _upload, _base64],
            "upload": [_upload, _direct, _base64],
            "base64": [_base64, _direct, _upload],
        }.get(mode, [_base64, _direct, _upload])
        for fn in order:
            try:
                u = fn()
                if asyncio.iscoroutine(u):
                    u = await u
                if u:
                    return u
            except Exception as e:
                logger.debug("[VC] 重放首轮视频（%s）失败: %s", getattr(fn, "__name__", "?"), e)
        return ""

    async def _first_media_part(self, sess, profile=None):
        """重放首轮媒体 → messages content 段列表；拿不到返回 None。

        frames：关键帧拼图（image_url）×N（内存没有就现补一次）
        native：整段视频（video_url，按首轮传输方式重建）
        """
        kind = (getattr(sess, "first_media_kind", "") or
                ("frames" if sess.grids_base64 else "native"))
        if kind == "none" and getattr(sess, "bvid", ""):
            kind = "frames"          # B站 AI 总结会话：有 bvid 就能按需补拼图
        if kind == "frames":
            grids = list(sess.grids_base64 or [])
            if not grids:
                try:
                    await self._ensure_session_grids(sess)
                except Exception as e:
                    logger.debug("[VC] 重放首轮拼图失败: %s", e)
                grids = list(sess.grids_base64 or [])
            if not grids:
                return None
            meta = build_meta(sess.duration, sess.total_frames, len(grids),
                              sess.scene_count, sess.timestamps)
            parts = [{"type": "text", "text": meta}]
            parts += [{"type": "image_url", "image_url": {"url": b, "detail": "high"}}
                      for b in grids]
            return parts
        if kind == "native":
            url = await self._first_video_url(sess, profile)
            if not url:
                return None
            return [{"type": "video_url", "video_url": {"url": url}}]
        return None

    async def _followup_first(self, sess, profile=None):
        """首轮问答的两条消息（user 带媒体 + assistant 结论）；不可用时返回 None。"""
        if (sess.source or "") == "audio" or not sess.analysis:
            return None
        try:
            parts = await self._first_media_part(sess, profile)
        except Exception as e:
            logger.debug("[VC] 重放首轮媒体失败: %s", e)
            parts = None
        if not parts:
            return None
        content = parts + [{"type": "text", "text": self._first_turn_text(sess)}]
        return [{"role": "user", "content": content},
                {"role": "assistant", "content": sess.analysis}]

    async def _supplement_frames(self, sess, ranges=None):
        """need_frames=true：为这次追问**额外补充**画面帧 → content 段列表（拿不到 None）。

        ranges=[[s,e],...] → 只抽这些时间段；None → 用全片拼图（没有就现抽）。
        """
        grids = []
        meta = ""
        try:
            if ranges:
                path = sess.compressed_path or ""
                if path and os.path.isfile(path):
                    work = os.path.join(self.other_cache_dir,
                                        f"fupf_{uuid.uuid4().hex[:6]}")
                    os.makedirs(work, exist_ok=True)
                    try:
                        res = await process_video(
                            path, work_dir=work,
                            max_file_mb=max(self.max_file_mb, 4096),
                            max_duration_sec=max(self.max_duration, int(sess.duration) + 1),
                            download_timeout=self.dl_timeout,
                            target_frames=self.target_frames,
                            scene_threshold=self.scene_threshold,
                            max_per_grid=self.max_per_grid, grid_cols=self.grid_cols,
                            cell_width=self.cell_width, cell_ratio=self.cell_ratio,
                            segments=[[float(a), float(b)] for a, b in ranges],
                            skip_compress=True, make_grids=True,
                            scene_detect=self.scene_detect)
                        if res.get("status") == "ok":
                            grids = list(res.get("grids_base64") or [])
                            meta = build_meta(sess.duration, res.get("total_frames", 0),
                                              len(grids), res.get("scene_count", 0),
                                              res.get("timestamps") or [])
                    finally:
                        await asyncio.to_thread(shutil.rmtree, work, ignore_errors=True)
            else:
                if not sess.grids_base64:
                    try:
                        await self._ensure_session_grids(sess)
                    except Exception as e:
                        logger.debug("[VC] 补充帧：补算拼图失败: %s", e)
                grids = list(sess.grids_base64 or [])
                if grids:
                    meta = build_meta(sess.duration, sess.total_frames, len(grids),
                                      sess.scene_count, sess.timestamps)
        except Exception as e:
            logger.info("[VC] 补充画面帧失败: %s", e)
        if not grids:
            return None
        parts = [{"type": "text", "text": meta}]
        parts += [{"type": "image_url", "image_url": {"url": b, "detail": "high"}}
                  for b in grids]
        return parts

    def _followup_messages(self, sess, question: str, first=None, supplement=None) -> list:
        """会话级追问的 messages：首轮（媒体+文字）+ 结论 + 历史问答 + 本次问题。

        first = 首轮 user/assistant 两条消息；拿不到媒体时退回纯文字首轮（同一段文字，无媒体）。
        supplement = need_frames 额外补充的帧 content 段（附在本次 user 消息里）。
        不使用 system 消息（资料与提示词都在首轮 user 文本里，等价于“原样重放首轮”）。
        """
        msgs = []
        if first:
            msgs.extend(first)
        elif sess.analysis:
            if (sess.source or "") == "audio":
                fq = (getattr(sess, "first_question", "") or "").strip() or "请分析这段音频"
                text = self.audio_default_prompt
                if (sess.doc_context or "").strip():
                    text += "\n\n" + sess.doc_context.strip()
                text += "\n\n" + fq
            else:
                text = self._first_turn_text(sess)
            msgs.append({"role": "user", "content": text})
            msgs.append({"role": "assistant", "content": sess.analysis})
        for h in (sess.history or []):
            role = "assistant" if str(h.get("role") or "") in ("bot", "assistant") else "user"
            txt = str(h.get("text") or "").strip()
            if txt:
                msgs.append({"role": role, "content": txt})
        if supplement:
            content = list(supplement) + [{"type": "text", "text": question}]
            msgs.append({"role": "user", "content": content})
        else:
            msgs.append({"role": "user", "content": question})
        return msgs

    async def _followup(self, sess, question, model_spec=None,
                        need_frames: bool = False, frame_ranges=None):
        """会话级追问：带上首轮媒体 + 整个对话历史，再问一次。

        need_frames=True 时**额外**给本次追问补充画面帧（frame_ranges 指定只抽哪几段）。
        """
        if not question:
            return (f"当前 session={sess.session_id}\n{self._link_line(sess.host_url)}"
                    f"{sess.analysis[:300]}\n追问用 session_id=\"{sess.session_id}\"")
        # 模型粘性：追问没指定 model 时，沿用该会话首次分析用的那一组
        spec = model_spec or sess.model_tag
        profile = (self._find_profile(spec) if spec else None) \
            or select_model(self._profiles, sess.duration, self.default_model) \
            or (self._profiles[0] if self._profiles else None)
        if not profile:
            raise VideoAnalysisError("无可用模型")
        if model_spec:                                   # 本次显式换了模型 → 更新会话
            sess.model_tag = profile.label or str(profile.group)

        # 纯音频会话：音频附在最后一条 user 消息上（模型要“听”）
        if (sess.source or "") == "audio":
            return await self._audio_followup(sess, profile, question)

        if not (sess.analysis or sess.transcript_doc):
            raise VideoAnalysisError("该会话的可用资料已过期（分析与转写都没了），请重新发送视频或重新分析")

        first = await self._followup_first(sess, profile)
        supplement = None
        if need_frames:
            supplement = await self._supplement_frames(sess, frame_ranges)
        messages = self._followup_messages(sess, question, first, supplement=supplement)
        try:
            ans = await analyze_chat(profile, messages)
        except Exception as e:
            raise VideoAnalysisError(f"追问失败: {type(e).__name__}: {e}") from e
        sess.add_turn(question, ans)
        note = "（未能补充画面，本次基于已有资料作答）\n" if (need_frames and not supplement) else ""
        return (f"🤖 {profile.name} | session={sess.session_id}\n"
                f"{self._link_line(sess.host_url)}{note}━━━\n{ans}")

    async def _audio_followup(self, sess, profile, question) -> str:
        """音频会话追问：同一段音频 + 会话历史（messages），音频附在最后一条 user 上。"""
        path = sess.source_url
        if not path or not os.path.isfile(path):
            raise VideoAnalysisError("音频文件已失效（可能被缓存清理），请重新发送或重新分析")
        messages = self._followup_messages(sess, question, first=None)
        try:
            ans = await analyze_audio_chat(profile, path, messages)
        except Exception as e:
            raise VideoAnalysisError(f"追问失败: {type(e).__name__}: {e}") from e
        sess.add_turn(question, ans)
        return (f"🤖 {profile.name} (audio) | session={sess.session_id}\n"
                f"━━━\n{ans}")


def _ts(s: float) -> str:
    return f"{int(s//60):02d}:{s - int(s//60)*60:06.3f}"


# ── NapCat stream 工具函数（模块级，供类内方法调用） ──────────

def _write_bytes(path: str, data: bytes) -> None:
    """同步写文件（供 asyncio.to_thread 调用，避免大块 base64 解码卡事件循环）。"""
    with open(path, "wb") as f:
        f.write(data)


def _b64_file(path: str) -> str:
    """读文件并 base64（同步，供 asyncio.to_thread 调用）。"""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


#: 能交给原生音频接口的扩展名（与 main.py 的 _AUDIO_EXT_RE 同源）
_AUDIO_SUFFIXES = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".oga",
                  ".opus", ".flac", ".amr", ".weba"}


def _sniff_audio_ext(raw: bytes) -> str:
    """按文件头判断音频扩展名（mime 缺失时用，避免 wav 被当成 mp3）。"""
    if raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        return ".wav"
    if raw[:4] == b"fLaC":
        return ".flac"
    if raw[:4] == b"OggS":
        return ".ogg"
    if raw[:4] == b"#!AMR":
        return ".amr"
    if raw[:4] == b"FORM":
        return ".wav"
    if raw[4:8] == b"ftyp":
        return ".m4a"
    if raw[:3] == b"ID3" or (raw and raw[0] == 0xFF and (raw[1] & 0xE0) == 0xE0):
        return ".mp3"
    return ".mp3"

def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _b64_chunk(chunk: bytes) -> str:
    return base64.b64encode(chunk).decode("ascii")


def _raise_for_stream(resp):
    if not isinstance(resp, dict):
        raise RuntimeError(f"stream response: {resp!r}")
    if resp.get("status") == "ok":
        return
    msg = (str(resp.get("data", {})) if isinstance(resp.get("data"), dict) else str(resp))[:200]
    if "unsupported" in msg.lower() or "not found" in msg.lower() or "unknown action" in msg.lower():
        raise RuntimeError(f"NapCat 不支持 upload_file_stream: {msg}")
    raise RuntimeError(f"stream 上传失败: {msg}")


def _extract_stream_path(resp) -> Optional[str]:
    data = resp.get("data")
    if isinstance(data, dict):
        for k in ("file_path", "path", "file"):
            v = data.get(k)
            if v: return str(v)
    for k in ("file_path", "path", "file"):
        v = resp.get(k)
        if v: return str(v)
    return None