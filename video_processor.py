"""
视频处理器 —— 压缩、抽帧、标注、拼图

策略（三级叠加，确保信息密度最大）：
  第一级：场景变换帧（scene change detection）— 捕捉镜头切换点
  第二级：I帧（关键帧）— 编码层面最清晰的帧，补充场景变化未覆盖的
  第三级：均匀抽帧 — 时序兜底，保证时间全覆盖

标注：每帧左上角标注 时间戳 + 帧类型（[I]关键帧 / [S]场景切换 / [P]） + 帧序号
拼图：按时间顺序排列，每张不超过 max_frames_per_grid 帧
"""
from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from io import BytesIO

import httpx

try:
    from .process_utils import run_subprocess
except ImportError:
    from process_utils import run_subprocess

# 下载视频时带的 UA（部分 CDN 会对默认 UA 返回 403）
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    Image = None
    ImageDraw = None
    ImageFont = None

# ── 字体加载 ──────────────────────────────────────────────
_FONT_CANDIDATES = [
    "/usr/share/fonts/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/NotoSansCJK-Regular.ttc",
    "/system/fonts/NotoSansCJK-Bold.ttc",
]


def _load_font(size: int = 14):
    for p in _FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


# ── 工具函数 ───────────────────────────────────────────────

def _ensure_ffmpeg() -> bool:
    """ffmpeg 与 ffprobe 必须同时可用（同步实现，调用方负责移出事件循环）。"""
    try:
        r1 = subprocess.run(["ffmpeg", "-version"], capture_output=True, timeout=5)
        if r1.returncode != 0:
            return False
        r2 = subprocess.run(["ffprobe", "-version"], capture_output=True, timeout=5)
        return r2.returncode == 0
    except Exception:
        return False


def _format_ts(seconds: float) -> str:
    """将秒数转为 MM:SS.mmm 格式"""
    m = int(seconds // 60)
    s = seconds - m * 60
    return f"{m:02d}:{s:06.3f}"


def _empty_video_info() -> dict:
    return {"duration": 0, "width": 0, "height": 0, "size": 0,
            "channels": 0, "sample_rate": 0}


def _video_info_from_result(r) -> dict:
    if r.returncode != 0:
        return _empty_video_info()
    try:
        info = json.loads(r.stdout)
    except Exception:
        return _empty_video_info()
    duration = 0
    width, height = 0, 0
    channels = 0
    sample_rate = 0
    for s in info.get("streams", []):
        if s.get("codec_type") == "video":
            duration = float(s.get("duration", 0) or info.get("format", {}).get("duration", 0))
            width = int(s.get("width", 0))
            height = int(s.get("height", 0))
            break
    for s in info.get("streams", []):
        if s.get("codec_type") == "audio":
            channels = int(s.get("channels", 0) or 0)
            sample_rate = int(s.get("sample_rate", 0) or 0)
            if not duration:
                duration = float(s.get("duration", 0) or info.get("format", {}).get("duration", 0))
            break
    file_size = int(info.get("format", {}).get("size", 0))
    return {"duration": duration, "width": width, "height": height, "size": file_size,
            "channels": channels, "sample_rate": sample_rate}


def _get_video_info(video_path: str) -> dict:
    """兼容旧同步调用；生产异步链路使用 get_video_info_async。"""
    cmd = ["ffprobe", "-v", "quiet", "-print_format", "json",
           "-show_format", "-show_streams", video_path]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except Exception:
        return _empty_video_info()
    return _video_info_from_result(r)


async def get_video_info_async(video_path: str) -> dict:
    """可取消的 ffprobe 探测；超时返回空信息，取消则终止进程并上抛。"""
    cmd = ["ffprobe", "-v", "quiet", "-print_format", "json",
           "-show_format", "-show_streams", video_path]
    try:
        r = await run_subprocess(cmd, timeout=30)
    except Exception:
        return _empty_video_info()
    return _video_info_from_result(r)


# ── 视频下载 ───────────────────────────────────────────────

class DownloadTooLarge(Exception):
    """下载体积超过调用方给定上限（流式检测，已中止）"""


async def download_video(url: str, dest: str, timeout: int = 120,
                         max_bytes: int = 0, headers: dict | None = None) -> str:
    """流式下载到 .part，完成后原子替换；超时/取消会关闭真实 HTTP 流。"""
    tmp = dest + ".part"

    async def _attempt(request_headers):
        async with httpx.AsyncClient(follow_redirects=True, timeout=timeout,
                                     trust_env=True) as client:
            async with client.stream("GET", url, headers=request_headers) as resp:
                resp.raise_for_status()
                if max_bytes > 0:
                    cl = resp.headers.get("Content-Length")
                    try:
                        if cl and int(cl) > max_bytes:
                            raise DownloadTooLarge(
                                f"文件 {int(cl) / 1048576:.1f}MB 超过上限 {max_bytes / 1048576:.0f}MB")
                    except ValueError:
                        pass
                total = 0
                with open(tmp, "wb") as f:
                    async for chunk in resp.aiter_bytes(65536):
                        total += len(chunk)
                        if max_bytes > 0 and total > max_bytes:
                            raise DownloadTooLarge(
                                f"下载已超过上限 {max_bytes / 1048576:.0f}MB，已中止")
                        await asyncio.to_thread(f.write, chunk)
        await asyncio.to_thread(os.replace, tmp, dest)
        return dest

    async def _with_fallback():
        try:
            return await _attempt(dict(headers or {"User-Agent": UA}))
        except DownloadTooLarge:
            raise
        except httpx.HTTPError:
            # 与旧实现一致：带 UA 失败时再用默认请求头尝试一次。
            return await _attempt({})

    try:
        return await asyncio.wait_for(_with_fallback(), timeout=timeout)
    except BaseException:
        # 只清临时文件；dest 若已有完整旧缓存，绝不能被失败下载误删。
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


# ── 视频压缩 ───────────────────────────────────────────────

async def compress_video(
    input_path: str,
    output_path: str,
    max_width: int = 720,
    crf: int = 28,
    audio_bitrate: str = "32k",
) -> str:
    """硬件加速压缩：缩放 720p + H.264 CRF28 + 低音频

    保持原时长不变，仅减小体积。
    """
    tmp = output_path + ".part.mp4"
    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-vf", f"scale='min({max_width},iw)':-2",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", str(crf),
        "-c:a", "aac", "-b:a", audio_bitrate,
        "-movflags", "+faststart",
        tmp,
    ]

    try:
        r = await run_subprocess(cmd, timeout=300)
        if r.returncode != 0:
            raise RuntimeError(f"压缩失败: {r.stderr[:500]}")
        await asyncio.to_thread(os.replace, tmp, output_path)
        return output_path
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


# ── 三级抽帧 ───────────────────────────────────────────────

def _parse_frames_csv(text: str) -> list:
    frames = []
    for line in text.strip().split("\n"):
        line = line.strip()
        if not line or "," not in line:
            continue
        parts = line.split(",")
        try:
            ts = float(parts[0])
        except (ValueError, IndexError):
            continue
        ft = parts[1].strip().upper() if len(parts) >= 2 and parts[1].strip() else "P"
        frames.append((ts, ft, 0.0))
    return frames


def _scan_all_frames_sync(video_path: str) -> list:
    """兼容旧同步调用；生产链路使用下方可取消异步版本。"""
    for entries in ("best_effort_timestamp_time,pict_type", "pts_time,pict_type",
                    "pkt_pts_time,pict_type"):
        cmd = ["ffprobe", "-v", "quiet", "-select_streams", "v:0",
               "-show_entries", f"frame={entries}", "-of", "csv=p=0", video_path]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        except Exception:
            continue
        frames = _parse_frames_csv(r.stdout) if r.returncode == 0 else []
        if frames:
            return frames
    return []


async def _scan_all_frames(video_path: str) -> list:
    """关键帧（I 帧）时间戳扫描。

    用 `-skip_frame nokey` 只解码关键帧：6 分钟视频 0.36s（旧的全帧扫描 6.8–10s）。
    拿不到任何关键帧时回退旧的全帧扫描（保持兼容）。
    """
    cmd = ["ffprobe", "-v", "quiet", "-select_streams", "v:0",
           "-skip_frame", "nokey",
           "-show_entries", "frame=best_effort_timestamp_time,pict_type",
           "-of", "csv=p=0", video_path]
    try:
        r = await run_subprocess(cmd, timeout=120)
        frames = _parse_frames_csv(r.stdout) if r.returncode == 0 else []
        if frames:
            return frames
    except Exception:
        pass
    for entries in ("best_effort_timestamp_time,pict_type", "pts_time,pict_type",
                    "pkt_pts_time,pict_type"):
        cmd = ["ffprobe", "-v", "quiet", "-select_streams", "v:0",
               "-show_entries", f"frame={entries}", "-of", "csv=p=0", video_path]
        try:
            r = await run_subprocess(cmd, timeout=120)
        except Exception:
            continue
        frames = _parse_frames_csv(r.stdout) if r.returncode == 0 else []
        if frames:
            return frames
    return []


async def detect_scenes(video_path: str, threshold: float = 0.3,
                        timeout: int = 300) -> list:
    """真·场景切换检测（ffmpeg scene score）→ [(timestamp, score), ...]。

    旧启发式（I 帧间隔突变）在恒定帧率视频上恒为 0（实测 6 分钟视频 0 个场景）。
    这里用 ffmpeg 的解码级 scene score（`select='gt(scene,阈值)'` + metadata），
    6 分钟 360p 视频约 4.2s、可检出上百个真实切换点。
    """
    try:
        th = max(0.01, min(0.95, float(threshold)))
    except (TypeError, ValueError):
        th = 0.3
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-i", video_path, "-an",
           "-vf", f"select='gt(scene,{th})',metadata=print:file=-",
           "-f", "null", "-"]
    try:
        r = await run_subprocess(cmd, timeout=timeout)
    except Exception:
        return []
    out = r.stdout or ""
    scenes = []
    cur_ts = None
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("frame:"):
            m = re.search(r"pts_time:([\d.]+)", line)
            cur_ts = float(m.group(1)) if m else None
        elif line.startswith("lavfi.scene_score=") and cur_ts is not None:
            try:
                scenes.append((cur_ts, float(line.split("=", 1)[1])))
            except ValueError:
                pass
            cur_ts = None
    scenes.sort(key=lambda x: x[0])
    return scenes


def _even_pick(seq, k):
    """从有序序列中均匀取 k 个（保序去重）。"""
    if k <= 0 or not seq:
        return []
    if len(seq) <= k:
        return list(seq)
    if k == 1:
        return [seq[len(seq) // 2]]
    step = (len(seq) - 1) / (k - 1)
    return list(dict.fromkeys(seq[int(round(i * step))] for i in range(k)))


def _pick_frame_times(seg_start: float, seg_end: float, n_frames: int,
                      iframe_ts: list, scene_ts: list) -> list:
    """三级选帧（确定性，纯 Python）：场景变化帧 → I 帧 → 均匀补帧。

    返回 [(timestamp, frame_type, source)]，按时间升序、数量 ≤ n_frames。
    - 场景帧最多占 1/3（`_even_pick` 均匀抽样，避免全挤在开头）
    - I 帧最多补到 2/3
    - 剩余用均匀时间点补齐（直接取时间点，不再 O(n) 找最近帧）
    """
    span = max(float(seg_end) - float(seg_start), 0.001)
    n_frames = max(1, int(n_frames))
    min_gap = max(0.05, min(0.3, span / max(n_frames * 2, 1)))
    picked = []

    def _add(ts, ftype, src):
        ts = float(ts)
        if ts < seg_start - 1e-6 or ts > seg_end + 1e-6:
            return False
        if any(abs(ts - p[0]) < min_gap for p in picked):
            return False
        picked.append((ts, ftype, src))
        return True

    sc = [float(t) for t in (scene_ts or []) if seg_start <= float(t) <= seg_end]
    for ts in _even_pick(sc, max(1, n_frames // 3)):
        _add(ts, "S", "scene")

    ifr = [float(t) for t in (iframe_ts or []) if seg_start <= float(t) <= seg_end]
    room = n_frames * 2 // 3 - len(picked)
    for ts in _even_pick(ifr, max(0, room)):
        _add(ts, "I", "ifr")

    need = n_frames - len(picked)
    if need > 0:
        interval = span / (need + 1)
        for k in range(1, need + 1):
            _add(seg_start + k * interval, "P", "uniform")

    # 仍不足（均匀点与已选帧撞了 min_gap）→ 换偏移再补一轮
    if len(picked) < n_frames:
        for k in range(n_frames):
            if len(picked) >= n_frames:
                break
            _add(seg_start + span * (k + 0.5) / n_frames, "P", "uniform")

    picked.sort(key=lambda x: x[0])
    return picked[:n_frames]


async def _extract_range(video_path: str, out_dir: str, all_frames: list,
                         seg_start: float, seg_end: float, n_frames: int,
                         scene_threshold: float, seg_idx: int = 0,
                         scene_times: list = None, concurrency: int = 6) -> list:
    """在指定区间三级抽帧；每个 ffmpeg 都能在取消/超时时被真正终止。

    先同步决定时间点（`_pick_frame_times`），再并发抽取（信号量限流）。
    """
    iframe_ts = [float(f[0]) for f in (all_frames or [])
                 if seg_start <= float(f[0]) <= seg_end]
    picks = _pick_frame_times(seg_start, seg_end, n_frames, iframe_ts, scene_times or [])
    if not picks:
        return []
    prefix = f"s{seg_idx}"
    sem = asyncio.Semaphore(max(1, int(concurrency or 1)))

    async def _one(i: int, ts: float, ft: str, src: str):
        fname = f"{prefix}_{src}_{i:04d}.jpg"
        fpath = os.path.join(out_dir, fname)
        async with sem:
            r = await run_subprocess(
                ["ffmpeg", "-y", "-ss", str(ts), "-i", video_path,
                 "-vframes", "1", "-qscale:v", "3", "-an", fpath], timeout=60)
        if r.returncode != 0 or not os.path.isfile(fpath) or os.path.getsize(fpath) == 0:
            return None
        return {"path": fpath, "timestamp": ts, "frame_type": ft,
                "frame_idx": i, "segment": seg_idx, "source": src}

    got = await asyncio.gather(*[_one(i, ts, ft, src)
                                 for i, (ts, ft, src) in enumerate(picks)])
    result = [g for g in got if g]
    result.sort(key=lambda x: x["timestamp"])
    for i, g in enumerate(result):
        g["frame_idx"] = i
    return result


def segment_frame_budget(seg_len: float, n_segments: int, target_frames: int) -> int:
    """按段长自适应帧数：每 ~2 秒 1 帧，最少 6 帧，不超过每段配额。

    多段时每段配额 = target_frames // 段数（总帧数不会失控）。
    """
    per_cap = target_frames if n_segments <= 1 else max(6, target_frames // n_segments)
    return int(max(6, min(per_cap, math.ceil(max(seg_len, 0.1) / 2))))


def normalize_segments(segments, duration: float) -> list:
    """校验并归一化区间：[[s,e],...] → [(s,e),...]，截断到 [0, duration]，丢弃空段。"""
    segs = []
    if not segments:
        return [(0.0, float(duration))]
    for item in segments:
        try:
            s, e = float(item[0]), float(item[1])
        except (TypeError, IndexError, ValueError):
            continue
        s = max(0.0, s)
        e = min(float(duration), e)
        if e - s >= 0.05:
            segs.append((s, e))
    return segs or [(0.0, float(duration))]


async def extract_frames(
    video_path: str,
    target_frames: int = 40,
    scene_threshold: float = 0.3,
    segments=None,
    out_dir: str | None = None,
    scene_detect: bool = True,
) -> list:
    """三级抽帧策略，返回 [{path, timestamp, frame_type, frame_idx, segment}, ...]

    segments: None/[] = 全片；[[start_sec, end_sec], ...] = 只抽这些区间。
    out_dir 由流水线传入时，调用方负责 finally 清理；默认自建目录则兼容
    旧的独立调用方式，并在失败、早退或没有有效帧路径时自行清理。
    scene_detect: 用 ffmpeg scene score 做真·场景变化检测（默认开）。
    """
    owns_out_dir = out_dir is None
    if owns_out_dir:
        out_dir = tempfile.mkdtemp(prefix="vcf_")
    else:
        os.makedirs(out_dir, exist_ok=True)
    keep_for_caller = False
    try:
        info = await get_video_info_async(video_path)
        duration = info.get("duration", 0)
        if duration <= 0:
            async def _probe_duration():
                cmd = ["ffmpeg", "-i", video_path, "-f", "null", "-"]
                try:
                    r = await run_subprocess(cmd, timeout=60)
                except Exception:
                    return 0.0
                m = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", r.stderr or "")
                if not m:
                    return 0.0
                return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
            duration = await _probe_duration()
        if duration <= 0:
            return []

        # 关键帧扫描（0.36s）与场景检测（~4s）互不依赖 → 并发
        async def _scenes():
            if not scene_detect:
                return []
            try:
                return await detect_scenes(video_path, scene_threshold)
            except Exception:
                return []

        all_frames, scenes = await asyncio.gather(_scan_all_frames(video_path), _scenes())
        scene_ts = [t for t, _s in (scenes or [])]

        segs = normalize_segments(segments, duration)
        n_seg = len(segs)
        result = []
        for si, (s, e) in enumerate(segs):
            n = segment_frame_budget(e - s, n_seg, target_frames)
            part = await _extract_range(
                video_path, out_dir, all_frames, s, e, n, scene_threshold, si,
                scene_times=scene_ts)
            result.extend(part)
        # 独立调用仍保留旧契约：有效 JPEG 交给调用方使用，不能提前删除。
        keep_for_caller = owns_out_dir and any(f.get("path") for f in result)
        return result
    finally:
        if owns_out_dir and not keep_for_caller:
            await asyncio.to_thread(shutil.rmtree, out_dir, ignore_errors=True)


async def clip_video(src: str, dst: str, start: float, end: float) -> tuple:
    """秒切视频片段（-c copy，起点对齐最近关键帧）。

    返回 (dst, 实际时长, 实际起点估算)。不重编码所以极快；
    起点可能提前 0~2 秒（对齐到关键帧），用时长差值反推估算实际起点。
    """
    start = max(0.0, float(start))
    req_dur = max(0.1, float(end) - start)
    tmp = dst + ".part.mp4"
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start),
        "-i", src,
        "-t", str(req_dur),
        "-c", "copy",
        "-avoid_negative_ts", "make_zero",
        "-movflags", "+faststart",
        tmp,
    ]

    try:
        r = await run_subprocess(cmd, timeout=180)
        if r.returncode != 0 or not os.path.exists(tmp) or os.path.getsize(tmp) == 0:
            raise RuntimeError(f"裁剪失败: {(r.stderr or '')[:300]}")
        info = await get_video_info_async(tmp)
        real_dur = float(info.get("duration") or req_dur)
        actual_start = max(0.0, start - max(0.0, real_dur - req_dur))
        await asyncio.to_thread(os.replace, tmp, dst)
        return dst, real_dur, actual_start
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


# ── 音频处理（语音转写用） ─────────────────────────────────

async def extract_audio(video_path: str, out_path: str, sample_rate: int = 16000,
                        timeout: int = 180) -> str:
    """从视频抽出单声道音频（16k PCM wav，ASR 通用格式）。

    只解码不重编码视频，10 分钟视频通常 1~2 秒。
    """
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vn",                      # 丢视频流
        "-ac", "1",                 # 单声道
        "-ar", str(sample_rate),    # 采样率
        "-c:a", "pcm_s16le",
        out_path,
    ]

    r = await run_subprocess(cmd, timeout=timeout)
    if r.returncode != 0 or not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        raise RuntimeError(f"抽音轨失败: {(r.stderr or '')[:300]}")
    return out_path


async def compress_audio(input_path: str, output_path: str,
                         bitrate: str = "64k") -> str:
    """音频压缩：单声道 + AAC（体积可控，语音/音乐都能听）。

    与 compress_video 同一套原子写 + 失败清理约定。
    """
    tmp = output_path + ".part.m4a"
    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-vn",                      # 纯音频：丢掉可能附带的封面图视频流
        "-ac", "1",
        "-c:a", "aac", "-b:a", bitrate,
        tmp,
    ]
    try:
        r = await run_subprocess(cmd, timeout=300)
        if r.returncode != 0:
            raise RuntimeError(f"音频压缩失败: {r.stderr[:500]}")
        await asyncio.to_thread(os.replace, tmp, output_path)
        return output_path
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


async def probe_audio(audio_path: str, max_file_mb: int = 50,
                      max_duration_sec: int = 0) -> dict:
    """探测音频（时长/声道/采样率/大小），并按上限校验。

    返回结构与 process_video 对齐：
        {"status": "ok" | "rejected" | "error", "error": str,
         "duration", "channels", "sample_rate", "file_size_mb", "bit_rate"}
    """
    if not await asyncio.to_thread(_ensure_ffmpeg):
        return {"status": "error", "error": "ffmpeg/ffprobe 不可用，请安装后重试"}
    try:
        file_size_mb = os.path.getsize(audio_path) / (1024 * 1024)
    except OSError as e:
        return {"status": "error", "error": f"音频文件不可读: {e}"}
    if max_file_mb > 0 and file_size_mb > max_file_mb:
        return {"status": "rejected",
                "error": f"音频文件过大 ({file_size_mb:.1f}MB > {max_file_mb}MB 限制)",
                "file_size_mb": file_size_mb}
    info = await get_video_info_async(audio_path)
    duration = float(info.get("duration") or 0)
    if duration <= 0:
        return {"status": "error", "error": "无法解析音频时长（文件可能损坏或不是音频）",
                "file_size_mb": file_size_mb}
    if max_duration_sec > 0 and duration > max_duration_sec:
        return {"status": "rejected",
                "error": f"音频时长过长 ({duration:.0f}s > {max_duration_sec}s 限制)",
                "duration": duration, "file_size_mb": file_size_mb}
    return {"status": "ok", "duration": duration, "file_size_mb": file_size_mb,
            "channels": info.get("channels", 0),
            "sample_rate": info.get("sample_rate", 0)}


async def concat_audio(paths, out_path: str, timeout: int = 180) -> str:
    """把多个音频片段按顺序拼成一个（多段时间段分析用）。

    统一重编码成 AAC，避免不同片段编码参数不一致导致拼接失败。
    paths 可以是路径列表（内部写临时清单）或已有的 concat 清单路径。
    """
    list_path = paths
    tmp_list = ""
    if isinstance(paths, (list, tuple)):
        tmp_list = out_path + ".list.txt"
        with open(tmp_list, "w", encoding="utf-8") as f:
            for p in paths:
                # concat demuxer 的单引号转义规则：' → '\''
                safe = os.path.abspath(p).replace("'", "'\\''")
                f.write(f"file '{safe}'\n")
        list_path = tmp_list
    tmp = out_path + ".part.m4a"
    cmd = [
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_path,
        "-vn", "-ac", "1", "-c:a", "aac", "-b:a", "64k",
        tmp,
    ]
    try:
        r = await run_subprocess(cmd, timeout=timeout)
        if r.returncode != 0 or not os.path.exists(tmp) or os.path.getsize(tmp) == 0:
            raise RuntimeError(f"音频拼接失败: {(r.stderr or '')[:300]}")
        await asyncio.to_thread(os.replace, tmp, out_path)
        return out_path
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    finally:
        if tmp_list:
            try:
                os.remove(tmp_list)
            except OSError:
                pass


async def detect_speech_ranges(audio_path: str, noise_db: float = -35.0,
                               min_silence: float = 0.4,
                               timeout: int = 180) -> tuple:
    """用 ffmpeg silencedetect 分析音轨，返回 (有声段列表, 总时长)。

    有声段 = 非静音区间，元素为 (start, end)，单位秒。
    这是 L2「非语音声音」标注的基础：有声段里 ASR 什么都没识别出来的部分，
    就是"有声音但没人说话"（音乐/音效/环境音）。
    """
    cmd = [
        "ffmpeg", "-i", audio_path,
        "-vn",                      # 只处理音频（传入视频文件时不白解码画面）
        "-af", f"silencedetect=noise={noise_db}dB:d={min_silence}",
        "-f", "null", "-",
    ]

    r = await run_subprocess(cmd, timeout=timeout)
    err = r.stderr or ""

    silences = []
    cur_start = None
    total = 0.0
    for line in err.splitlines():
        m = re.search(r"silence_start:\s*([\d.]+)", line)
        if m:
            cur_start = float(m.group(1)); continue
        m = re.search(r"silence_end:\s*([\d.]+)", line)
        if m:
            end = float(m.group(1))
            if cur_start is not None:
                silences.append((cur_start, end))
            cur_start = None; continue
        m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", line)
        if m:
            total = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))

    # 静音段的补集 = 有声段
    speech = []
    cursor = 0.0
    for s, e in silences:
        if s > cursor + 0.01:
            speech.append((cursor, s))
        cursor = max(cursor, e)
    end_of_audio = total if total > 0 else (silences[-1][1] if silences else 0.0)
    if end_of_audio > cursor + 0.01:
        speech.append((cursor, end_of_audio))
    return speech, end_of_audio


def merge_ranges(ranges, gap: float = 0.6, max_len: float = 30.0, max_count: int = 80):
    """合并/切分有声段为 ASR 友好的块。

    - 相邻间隔 < gap 的段合并
    - 单块超过 max_len 的再切开
    - 若算出来的块数超过 max_count，**成倍放大块长重切**（保住全部内容，
      只牺牲时间精度），而不是丢尾——长视频不会因此丢掉后半段。
    """
    if not ranges:
        return []

    def _build(ml: float, gp: float):
        merged = []
        cur_s, cur_e = ranges[0]
        for s, e in ranges[1:]:
            if s - cur_e <= gp and (e - cur_s) <= ml:
                cur_e = e
            else:
                merged.append((cur_s, cur_e))
                cur_s, cur_e = s, e
        merged.append((cur_s, cur_e))

        out = []
        for s, e in merged:
            while e - s > ml:
                out.append((s, s + ml))
                s += ml
            if e - s > 0.05:
                out.append((s, e))
        return out

    out = _build(max_len, gap)
    rounds = 0
    while len(out) > max_count and rounds < 8:
        # 块数由「间隔阈值」决定，块长只是上限 —— 两个都要放宽才压得下来
        max_len *= 2
        gap *= 2
        out = _build(max_len, gap)
        rounds += 1
    return out[:max_count] if len(out) > max_count else out


async def slice_audio(audio_path: str, out_path: str, start: float, end: float,
                      timeout: int = 60) -> str:
    """按时间区间切出一小段音频（给 ASR 逐块识别用）"""
    dur = max(0.05, float(end) - float(start))
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{max(0.0, float(start)):.3f}",
        "-i", audio_path,
        "-t", f"{dur:.3f}",
        "-c", "copy",
        out_path,
    ]

    r = await run_subprocess(cmd, timeout=timeout)
    if r.returncode != 0 or not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        raise RuntimeError(f"音频切块失败: {(r.stderr or '')[:200]}")
    return out_path


async def slice_audio_precise(audio_path: str, out_path: str, start: float, end: float,
                              sample_rate: int = 16000, timeout: int = 120) -> str:
    """按时间区间精确切一段音频（重编码 16k 单声道 wav；分段并发 ASR 用）。

    与 slice_audio（-c copy，切点不精确）的区别：这里重编码，起点/终点精确到毫秒，
    各段拼起来的时间轴可直接加偏移还原。
    """
    dur = max(0.05, float(end) - float(start))
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{max(0.0, float(start)):.3f}",
        "-t", f"{dur:.3f}",
        "-i", audio_path,
        "-vn",
        "-ac", "1", "-ar", str(sample_rate),
        "-c:a", "pcm_s16le",
        out_path,
    ]
    r = await run_subprocess(cmd, timeout=timeout)
    if r.returncode != 0 or not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        raise RuntimeError(f"音频切块失败: {(r.stderr or '')[:200]}")
    return out_path


async def clip_audio(src: str, dst: str, start: float, end: float,
                     timeout: int = 180) -> tuple:
    """秒切音频片段（重编码，保证起点精确）。

    与 clip_video 的区别：音频没有关键帧，`-c copy` 在任意位置都切不准，
    所以这里重新编码成单声道 AAC；返回 (dst, 实际时长, 实际起点)。
    """
    start = max(0.0, float(start))
    req_dur = max(0.1, float(end) - start)
    tmp = dst + ".part.m4a"
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start:.3f}",
        "-i", src,
        "-t", f"{req_dur:.3f}",
        "-vn", "-ac", "1", "-c:a", "aac", "-b:a", "64k",
        tmp,
    ]
    try:
        r = await run_subprocess(cmd, timeout=timeout)
        if r.returncode != 0 or not os.path.exists(tmp) or os.path.getsize(tmp) == 0:
            raise RuntimeError(f"音频裁剪失败: {(r.stderr or '')[:300]}")
        info = await get_video_info_async(tmp)
        real_dur = float(info.get("duration") or req_dur)
        await asyncio.to_thread(os.replace, tmp, dst)
        return dst, real_dur, start
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


# ── 时间戳标注 ─────────────────────────────────────────────

def stamp_frame(frame_img: Image.Image, timestamp: float,
                frame_type: str = "", frame_idx: int = 0) -> Image.Image:
    """在帧图像左上角叠加时间戳 + 帧类型 + 帧序号

    半透明黑底 + 黄色文字，清晰可辨。
    """
    draw = ImageDraw.Draw(frame_img)
    w = frame_img.width

    text = f"{_format_ts(timestamp)}"
    if frame_type:
        text = f"{_format_ts(timestamp)} [{frame_type}]"
    if frame_idx > 0:
        text += f" #{frame_idx}"

    font = _load_font(max(12, w // 24))
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0] + 10
    th = bbox[3] - bbox[1] + 6

    # 半透明黑底（RGB 无 alpha，用实色底 + 黄字保证可读）
    draw.rectangle([(0, 0), (tw, th)], fill=(0, 0, 0))

    # 黄色文字
    draw.text((5, 3), text, fill=(255, 255, 0), font=font)

    return frame_img


# ── 拼图合成 ───────────────────────────────────────────────

def _composite_grid_sync(
    frames: list[dict],
    cols: int = 5,
    max_per_grid: int = 20,
    cell_width: int = 320,
    cell_ratio: str = "16:9",
    duration: float = 0,
    video_width: int = 0,
    video_height: int = 0,
    scene_count: int = 0,
    seg_label: str = "",
) -> list[Image.Image]:
    """拼图合成（同步实现；由 composite_grid 丢到线程池执行）。

    ⚠️ PIL 的 LANCZOS 缩放与逐帧绘制都是纯 CPU 重活，必须离开事件循环。
    """
    if not frames:
        return []

    # 计算 cell 尺寸
    if cell_ratio == "16:9":
        cell_h = int(cell_width * 9 / 16)
    elif cell_ratio == "4:3":
        cell_h = int(cell_width * 3 / 4)
    elif cell_ratio == "1:1":
        cell_h = cell_width
    else:  # auto — 按第一帧比例
        try:
            first = Image.open(frames[0]["path"])
            r = first.height / first.width
            cell_h = int(cell_width * r)
        except Exception:
            cell_h = int(cell_width * 9 / 16)

    # 分片
    chunks = [frames[i:i + max_per_grid] for i in range(0, len(frames), max_per_grid)]
    results = []

    for chunk_idx, chunk in enumerate(chunks):
        total = len(chunk)
        rows = math.ceil(total / cols)
        # 实际列数：如果最后一行不满，用实际数量
        actual_cols = min(cols, total)

        grid_w = actual_cols * cell_width
        grid_h = rows * cell_h + 24  # 多24px底部信息条

        grid_img = Image.new("RGB", (grid_w, grid_h), (30, 30, 30))

        for i, f in enumerate(chunk):
            # 打开帧
            try:
                img = Image.open(f["path"]).convert("RGB")
            except Exception:
                img = Image.new("RGB", (cell_width, cell_h), (60, 60, 60))

            # 缩放 + 裁剪到目标比例
            img_w, img_h = img.size
            target_ratio = cell_width / cell_h
            src_ratio = img_w / img_h

            if src_ratio > target_ratio:
                new_w = int(img_h * target_ratio)
                offset = (img_w - new_w) // 2
                img = img.crop((offset, 0, offset + new_w, img_h))
            elif src_ratio < target_ratio:
                new_h = int(img_w / target_ratio)
                offset = (img_h - new_h) // 2
                img = img.crop((0, offset, img_w, offset + new_h))

            img = img.resize((cell_width, cell_h), Image.LANCZOS)

            # 标注时间戳
            stamp_frame(
                img,
                timestamp=f.get("timestamp", 0),
                frame_type=f.get("frame_type", ""),
                frame_idx=f.get("frame_idx", 0),
            )

            # 粘贴到 grid 对应位置
            r, c = divmod(i, cols)
            x = c * cell_width
            y = r * cell_h
            grid_img.paste(img, (x, y))

        # 底部信息条
        if duration > 0:
            draw_bot = ImageDraw.Draw(grid_img)
            info_font = _load_font(11)
            info_text = (
                (seg_label or "") +
                f"拼图 {chunk_idx + 1}/{len(chunks)} | "
                f"帧: {total} | "
                f"时间: {_format_ts(chunk[0]['timestamp'])} ~ {_format_ts(chunk[-1]['timestamp'])}"
            )
            if video_width and video_height:
                info_text += f" | 原分辨率: {video_width}×{video_height}"
            if scene_count > 0:
                info_text += f" | 场景变化: {scene_count}"
            draw_bot.text((6, grid_h - 20), info_text, fill=(180, 180, 180), font=info_font)

        results.append(grid_img)

    return results


async def composite_grid(
    frames: list[dict],
    cols: int = 5,
    max_per_grid: int = 20,
    cell_width: int = 320,
    cell_ratio: str = "16:9",
    duration: float = 0,
    video_width: int = 0,
    video_height: int = 0,
    scene_count: int = 0,
    seg_label: str = "",
) -> list[Image.Image]:
    """将帧列表合成一张或多张拼图（在线程池里跑，不阻塞事件循环）

    返回 Image.Image 列表（帧数超 max_per_grid 自动分片）
    """
    if not frames:
        return []
    return await asyncio.to_thread(
        _composite_grid_sync, frames, cols, max_per_grid, cell_width, cell_ratio,
        duration, video_width, video_height, scene_count, seg_label)


# ── 保存拼图为 base64 ─────────────────────────────────────

def grid_to_base64(grid: Image.Image, quality: int = 85) -> str:
    """拼图 → base64 Data URL"""
    buf = BytesIO()
    grid.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


# ── 完整流水线 ─────────────────────────────────────────────

async def process_video(
    video_url: str,
    work_dir: str = None,
    max_file_mb: int = 200,
    max_duration_sec: int = 600,
    download_timeout: int = 120,
    # 压缩参数
    compress_max_width: int = 720,
    compress_crf: int = 28,
    # 抽帧参数
    target_frames: int = 40,
    scene_threshold: float = 0.3,
    # 拼图参数
    max_per_grid: int = 20,
    grid_cols: int = 5,
    cell_width: int = 320,
    cell_ratio: str = "16:9",
    # 区间参数：None = 全片；[[start_sec, end_sec], ...] = 只处理这些区间
    segments=None,
    # 只处理片段时可跳过全片压缩（省时），抽帧直接读原片
    skip_compress: bool = False,
    # 文件小于该值(MB)时也跳过压缩（上传模式：小文件保画质直接传）
    skip_compress_if_under_mb: float = 0,
    # False = 不抽帧/不拼图（native 懒抽帧：降级或追问时再按需补）
    make_grids: bool = True,
    # 用 ffmpeg scene score 做真·场景变化检测
    scene_detect: bool = True,
) -> dict:
    """完整流水线：下载→压缩→抽帧→标注→拼图

    返回结构：
        {
            "status": "ok" | "rejected" | "error",
            "error": str,           # 仅错误时
            "duration": float,      # 视频总时长
            "width": int, "height": int,
            "file_size_mb": float,
            "compressed_path": str,     # 压缩后视频路径（原生模式用）
            "compressed_size_mb": float,
            "grids_base64": list[str],  # 拼图 base64 列表（帧模式用）
            "grid_count": int,
            "scene_count": int,
            "total_frames": int,
            "timestamps": list[float],  # 所有帧的时间戳
        }
    """
    if not await asyncio.to_thread(_ensure_ffmpeg):
        return {"status": "error", "error": "ffmpeg/ffprobe 不可用，请安装后重试"}

    if work_dir is None:
        work_dir = tempfile.mkdtemp(prefix="vc_")
    else:
        os.makedirs(work_dir, exist_ok=True)

    raw_path = os.path.join(work_dir, "raw.mp4")
    compressed_path = os.path.join(work_dir, "compressed.mp4")
    is_local = os.path.isfile(video_url)

    try:
        # 1. 下载（仅当是 URL 时）
        start = time.time()
        if is_local:
            raw_path = video_url
        else:
            # 边下边限流：超过 max_file_mb 直接中止，避免把磁盘写满
            await download_video(video_url, raw_path, timeout=download_timeout,
                                 max_bytes=int(max_file_mb * 1024 * 1024))

        # 2. 检查大小
        file_size_mb = os.path.getsize(raw_path) / (1024 * 1024)
        if file_size_mb > max_file_mb:
            # ⚠️ 只删「我们下载的临时文件」：本地文件是用户/缓存的东西，
            #    不能因为超限就删掉（曾会误删 data/ 下的缓存视频）
            if not is_local:
                try: os.remove(raw_path)
                except OSError: pass
            return {
                "status": "rejected",
                "error": f"视频文件过大 ({file_size_mb:.1f}MB > {max_file_mb}MB 限制)",
                "file_size_mb": file_size_mb,
            }

        # 3. 获取基本信息
        info = await get_video_info_async(raw_path)
        duration = info.get("duration", 0)
        width = info.get("width", 0)
        height = info.get("height", 0)

        if duration > max_duration_sec:
            if not is_local:
                try: os.remove(raw_path)
                except OSError: pass
            return {
                "status": "rejected",
                "error": f"视频时长过长 ({duration:.0f}s > {max_duration_sec}s 限制)",
                "file_size_mb": file_size_mb,
                "duration": duration,
            }

        # 4. 压缩（保持时长，缩小体积）
        #    skip_compress → 跳过；skip_compress_if_under_mb>0 且文件更小 → 也跳过
        do_compress = not skip_compress
        if do_compress and skip_compress_if_under_mb > 0 and file_size_mb <= skip_compress_if_under_mb:
            do_compress = False
        if do_compress:
            try:
                await compress_video(raw_path, compressed_path,
                                     max_width=compress_max_width,
                                     crf=compress_crf)
            except Exception:
                # 压缩失败，改用原文件
                compressed_path = raw_path
        else:
            compressed_path = raw_path

        compressed_size_mb = os.path.getsize(compressed_path) / (1024 * 1024)
        compress_ratio = compressed_size_mb / file_size_mb if file_size_mb > 0 else 1

        segs_all = normalize_segments(segments, duration)

        # native 懒抽帧：跳过抽帧/拼图（降级或追问时再按需补），省 7~19s
        if not make_grids:
            return {
                "status": "ok",
                "duration": duration,
                "width": width,
                "height": height,
                "file_size_mb": file_size_mb,
                "compressed_path": compressed_path,
                "compressed_size_mb": compressed_size_mb,
                "compress_ratio": compress_ratio,
                "grids_base64": [],
                "grid_count": 0,
                "scene_count": 0,
                "total_frames": 0,
                "timestamps": [],
                "segments": [[s, e] for s, e in segs_all],
                "elapsed_sec": time.time() - start,
            }

        # 5. 抽帧（可指定区间）。JPEG 只用于本轮拼图，转 base64 后必须删除。
        frames_dir = tempfile.mkdtemp(prefix="vcf_")
        try:
            frames = await extract_frames(
                compressed_path if os.path.exists(compressed_path) else raw_path,
                target_frames=target_frames,
                scene_threshold=scene_threshold,
                segments=segments,
                out_dir=frames_dir,
                scene_detect=scene_detect,
            )

            # 统计真实场景变化帧数（此前误用 I 帧数量）
            scene_count = sum(1 for f in frames if f.get("source") == "scene")

            # 6. 拼图：按段分别拼（段数 > 1 时在底部标注段号与区间）
            segs = normalize_segments(segments, duration)
            multi = len(segs) > 1
            grids = []
            for si, (seg_s, seg_e) in enumerate(segs):
                seg_frames = [f for f in frames if f.get("segment", 0) == si]
                if not seg_frames:
                    continue
                label = (f"段{si + 1}/{len(segs)} {_format_ts(seg_s)}~{_format_ts(seg_e)} | "
                         if multi else "")
                grids.extend(await composite_grid(
                    seg_frames,
                    cols=grid_cols,
                    max_per_grid=max_per_grid,
                    cell_width=cell_width,
                    cell_ratio=cell_ratio,
                    duration=duration,
                    video_width=width,
                    video_height=height,
                    scene_count=scene_count,
                    seg_label=label,
                ))

            # 7. 转 base64（JPEG 编码是 CPU 重活，丢线程池，别卡住事件循环）
            grids_b64 = await asyncio.to_thread(
                lambda: [grid_to_base64(g) for g in grids])

            elapsed = time.time() - start

            return {
                "status": "ok",
                "duration": duration,
                "width": width,
                "height": height,
                "file_size_mb": file_size_mb,
                "compressed_path": compressed_path,
                "compressed_size_mb": compressed_size_mb,
                "compress_ratio": compress_ratio,
                "grids_base64": grids_b64,
                "grid_count": len(grids),
                "scene_count": scene_count,
                "total_frames": len(frames),
                "timestamps": [f["timestamp"] for f in frames],
                "segments": [[s, e] for s, e in segs],
                "elapsed_sec": elapsed,
            }
        finally:
            await asyncio.to_thread(shutil.rmtree, frames_dir, ignore_errors=True)

    except asyncio.TimeoutError:
        return {"status": "error", "error": f"视频下载超时 ({download_timeout}s)"}
    except Exception as e:
        return {"status": "error", "error": f"视频处理异常: {type(e).__name__}: {str(e)[:200]}"}