"""v1.19.0 纯音频理解回归（离线，不访问外网）

覆盖：
  A. 音频探测/压缩/精确裁剪/拼接（真 ffmpeg）
  B. llm_proxy：input_audio 请求体、格式与 MIME 映射、模式硬隔离、体积上限
  C. 插件链路：_tool_analyze 识别纯音频 → 后台任务 → _audio_analyze 结果
  D. 不破坏视频：同一工具传 mp4 仍走视频链路；缓存列表互不污染
  E. 音频追问占并发槽（gate）

跑法：cd <插件目录> && python3 tests/audit_audio_v1190.py
"""
async def _wait_until(pred, timeout=6.0, step=0.05):
    """轮询等条件成立（替代固定 sleep，避免慢机器上的竞态）。"""
    import time as _t
    end = _t.monotonic() + timeout
    while _t.monotonic() < end:
        try:
            if pred():
                return True
        except Exception:
            pass
        await asyncio.sleep(step)
    return False


import asyncio
import base64
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import selfcheck as sc          # 复用真实的 core 桩件与 build_plugin
import video_processor as vp
import llm_proxy

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(("✓" if cond else "✗"), name, ("" if cond else f" <-- {detail}"))


def make_audio(path, seconds=3, freq=440):
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=16000",
        "-t", str(seconds), "-ac", "1", "-c:a", "libmp3lame", str(path),
    ], check=True, timeout=60)
    return path


def make_video(path, seconds=2):
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", "testsrc=size=96x96:rate=6",
        "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=16000",
        "-t", str(seconds), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path),
    ], check=True, timeout=60)
    return path


# ── A. 音频处理原语 ──

async def audio_primitives(root):
    src = make_audio(root / "a.mp3", 3)

    probe = await vp.probe_audio(src, max_file_mb=50, max_duration_sec=0)
    check("探测：状态 ok 且有真实时长", probe["status"] == "ok" and probe["duration"] > 2.0,
          str(probe))
    check("探测：采样率被解析出来", probe.get("sample_rate") == 16000, str(probe))
    over = await vp.probe_audio(src, max_file_mb=50, max_duration_sec=1)
    check("探测：超时长被拒绝", over["status"] == "rejected" and "时长" in over["error"])
    tiny = await vp.probe_audio(src, max_file_mb=0, max_duration_sec=0)
    check("探测：0 表示不限制", tiny["status"] == "ok")

    out = await vp.compress_audio(src, str(root / "a.m4a"))
    check("压缩：产出非空且能被识别", os.path.getsize(out) > 0
          and (await vp.get_video_info_async(out))["duration"] > 2.0)

    clip = str(root / "clip.m4a")
    dst, real_dur, start = await vp.clip_audio(src, clip, 1.0, 2.0)
    check("裁剪：返回实际时长与起点", abs(start - 1.0) < 1e-6 and 0.5 < real_dur < 1.6,
          f"dur={real_dur}")

    clip2 = str(root / "clip2.m4a")
    await vp.clip_audio(src, clip2, 2.0, 3.0)
    merged = await vp.concat_audio([clip, clip2], str(root / "merged.m4a"))
    info = await vp.get_video_info_async(merged)
    check("拼接：时长约为两段之和", 1.2 < float(info["duration"]) < 3.4,
          str(info.get("duration")))


# ── B. 模型调用层 ──

def proxy_checks():
    check("格式映射：mp3/wav/m4a",
          (llm_proxy.audio_format("x.mp3"), llm_proxy.audio_format("x.wav"),
           llm_proxy.audio_format("x.m4a")) == ("mp3", "wav", "m4a"))
    check("格式映射：未知扩展名回退 mp3", llm_proxy.audio_format("x.bin") == "mp3")
    check("MIME 映射：mp3 → audio/mp3", llm_proxy.audio_mime("x.mp3") == "audio/mp3")
    meta = llm_proxy.build_audio_meta(duration=12.3, channels=1, sample_rate=16000,
                                     file_size_mb=0.4)
    check("音频元信息口径是音频不是视频", "音频理解" in meta and "12.3" in meta
          and "16000Hz" in meta and "视频" not in meta)

    frames_profile = llm_proxy.ModelProfile(
        group=1, enabled=True, name="m", api_base="https://x/v1", api_key="k",
        mode="frames", priority=1, max_video_sec=60)
    try:
        asyncio.run(llm_proxy.analyze_audio_native(frames_profile, __file__, "q", "p"))
        blocked = False
    except RuntimeError as e:
        blocked = "frames" in str(e)
    check("frames 组被硬拦截（不会把音频发给纯视觉模型）", blocked)

    # 体积上限：建一个 >AUDIO_MAX_MB 的假文件（不真正读内容）
    tmp = tempfile.mktemp(suffix=".mp3")
    with open(tmp, "wb") as f:
        f.seek(llm_proxy.AUDIO_MAX_MB * 1024 * 1024 + 10)
        f.write(b"\0")
    try:
        big = llm_proxy.ModelProfile(
            group=2, enabled=True, name="m", api_base="https://x/v1", api_key="k",
            mode="native", priority=1, max_video_sec=60)
        asyncio.run(llm_proxy.analyze_audio_native(big, tmp, "q", "p"))
        rejected = False
    except RuntimeError as e:
        rejected = "上限" in str(e)
    finally:
        os.remove(tmp)
    check("超过 AUDIO_MAX_MB 被明确拒绝", rejected)


class _FakeCompletions:
    def __init__(self, sink):
        self.sink = sink

    async def create(self, **kwargs):
        self.sink.update(kwargs)

        class M:
            content = "ANSWER"

        class C:
            message = M()

        class R:
            choices = [C()]

        return R()


class _FakeClient:
    def __init__(self, sink):
        self.chat = types.SimpleNamespace(completions=_FakeCompletions(sink))

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def request_shape(root):
    """用假客户端抓真实请求体：确认是 input_audio + 正确 format。"""
    src = make_audio(root / "shape.mp3", 1)
    sink = {}
    orig = llm_proxy.AsyncOpenAI
    llm_proxy.AsyncOpenAI = lambda **kw: _FakeClient(sink)
    try:
        profile = llm_proxy.ModelProfile(
            group=1, enabled=True, name="mimo", api_base="https://x/v1", api_key="k",
            mode="native", priority=1, max_video_sec=60)
        ans = asyncio.run(llm_proxy.analyze_audio_native(profile, src, "问题", "提示"))
    finally:
        llm_proxy.AsyncOpenAI = orig
    content = sink["messages"][0]["content"]
    part = content[0]
    check("请求体第一段是 input_audio", part["type"] == "input_audio", str(part)[:120])
    check("input_audio 带 data 与 format",
          part["input_audio"]["format"] == "mp3" and len(part["input_audio"]["data"]) > 100)
    check("提示词与问题都进入 text 段",
          "提示" in content[1]["text"] and "问题" in content[1]["text"])
    check("返回值透传模型回答", ans == "ANSWER")


# ── C/D/E. 插件链路 ──

class Ev:
    def __init__(self, sid="qq:gm:audio"):
        self.session = types.SimpleNamespace(sid=sid)
        self.adapter = types.SimpleNamespace(name="qq", platform="QQ")
        self.message = types.SimpleNamespace(message_id="m", chain=[])


async def plugin_flow(root):
    inst, mm = sc.build_plugin(str(root), {"notice_coalesce_sec": 0,
                                           "async_analyze": True,
                                           "max_parallel_per_chat": 3})
    notices = []
    inst.ctx.publish_notice = lambda sid, chain, is_mentioned=True: sc._fake_notice(
        notices, sid, chain)
    inst._profiles = [llm_proxy.ModelProfile(
        group=1, enabled=True, name="mimo", api_base="https://x/v1", api_key="k",
        mode="native", priority=1, max_video_sec=600, label="M")]
    inst.other_cache_dir = str(root / "cache")
    os.makedirs(inst.other_cache_dir, exist_ok=True)

    calls = []

    async def fake_audio_native(profile, path, question, prompt, **kw):
        calls.append((profile.name, path, question, prompt))
        await asyncio.sleep(0.05)
        return "这是一段 440Hz 的测试音"

    mm.analyze_audio_native = fake_audio_native       # main.py 按名字导入，需同时打补丁
    inst._audio_analyze.__globals__["analyze_audio_native"] = fake_audio_native

    chat_calls = []

    async def fake_audio_chat(profile, path, messages):
        chat_calls.append((profile.name, path, messages))
        await asyncio.sleep(0.05)
        return "追问的回答"

    mm.analyze_audio_chat = fake_audio_chat
    inst._audio_followup.__globals__["analyze_audio_chat"] = fake_audio_chat

    src = make_audio(root / "voice.mp3", 2)
    ev = Ev()
    r = await inst._tool_analyze(ev, local_path=str(src))
    check("纯音频首次分析被受理（后台）", "已开始分析音频" in r or "已排队" in r, repr(r[:120]))
    await _wait_until(lambda: len(calls) >= 1 and len(inst._sessions) >= 1)
    check("真的调用了音频原生接口", len(calls) == 1 and calls[0][0] == "mimo", str(calls))
    check("音频提示词用的是音频版（不要求描述画面）",
          "音频" in calls[0][3] and "视频" not in calls[0][3], calls[0][3][:60])
    body = "".join(n[1] for n in notices)
    check("通告头是「音频分析完成」", "音频分析完成" in body, body[:80])
    check("结果里带 session_id 便于追问", "session_id=" in body)

    sess_ids = list(inst._sessions)
    check("音频会话被登记", len(sess_ids) == 1)
    sid0 = sess_ids[0]
    check("会话来源标记为 audio", inst._sessions[sid0].source == "audio")

    # 音频追问：会话级 messages（system 资料 + 首轮问答 + 本次追问）
    calls.clear(); chat_calls.clear()
    r2 = await inst._tool_analyze(ev, session_id=sid0, question="再具体点")
    await _wait_until(lambda: len(chat_calls) >= 1)
    _cm = chat_calls[-1][2] if chat_calls else []
    check("音频追问走会话级 messages（首轮文字 + 结论 + 追问，无 system）",
          len(chat_calls) == 1 and len(_cm) >= 3 and _cm[0].get("role") == "user"
          and _cm[1].get("role") == "assistant"
          and _cm[-1].get("role") == "user" and _cm[-1].get("content") == "再具体点"
          and all(m.get("role") != "system" for m in _cm),
          str(_cm)[:160])
    check("音频追问返回结果文本", "🤖" in r2 or "已开始" in r2 or "已排队" in r2, repr(r2[:120]))
    check("音频追问不额外占并发槽", inst._running_count(ev.session.sid) == 0,
          str(inst._running_count(ev.session.sid)))

    # 视频不受影响：同一工具传 mp4 仍走视频链路（这里把视频入口换成桩件）
    hit = []

    async def fake_vision(sess_id, sid, stype, surl, bvid, question, segments=None,
                          model_spec=None):
        hit.append(stype)
        s = mm.VideoSession(sess_id, sid, stype, surl)
        s.analysis = "视频结果"
        s.analysis_model = "M"
        inst._register_session(s, sid)
        return f"🎬 视频分析完成\n📌 session_id={sess_id}\n━━━\n视频结果"

    inst._vision = fake_vision
    vid = make_video(root / "v.mp4")
    await inst._tool_analyze(ev, local_path=str(vid))
    await _wait_until(lambda: len(hit) >= 1)
    check("mp4 仍走视频链路（不误判成音频）", hit == ["local"], str(hit))
    check("视频缓存与音频缓存互不污染",
          all(not c.get("path", "").endswith(".mp3") for c in
              (inst._cached_videos.get(ev.session.sid) or [])))

    # 内联音频（QQ 的 Record 是 base64，没有 URL）：要落盘才能交给模型
    b64 = base64.b64encode(open(src, "rb").read()).decode()
    p1 = await inst._cache_inline_audio(ev.session.sid, b64, mime="audio/mpeg", name="qq.mp3")
    p2 = await inst._cache_inline_audio(ev.session.sid, b64, mime="audio/mpeg", name="qq.mp3")
    check("内联音频落盘成功", bool(p1) and os.path.isfile(p1) and os.path.getsize(p1) > 0)
    check("同一内容不重复写（按内容哈希复用）", p1 == p2)
    check("落盘文件被登记进音频列表",
          any(c.get("path") == p1 for c in (inst._cached_audios.get(ev.session.sid) or [])))
    check("落盘后无残留 .part 临时文件",
          not [f for f in os.listdir(inst.other_cache_dir) if ".part" in f])    # 超上限的内联音频直接放弃缓存（与 URL 来源同一条限制）
    inst.max_audio_mb = 1
    big = base64.b64encode(b"\0" * (2 * 1024 * 1024)).decode()
    p3 = await inst._cache_inline_audio(ev.session.sid, big, mime="audio/mpeg", name="big.mp3")
    check("内联音频超过上限时不落盘", p3 == "")
    # 包装形式与格式推断：base64:// 前缀、data URL、无 mime 的 wav 不能存成 .mp3
    wrapped = await inst._cache_inline_audio(
        ev.session.sid, "base64://" + base64.b64encode(open(src, "rb").read()).decode(),
        name="wrapped.mp3")
    check("base64:// 包装可解析", bool(wrapped) and os.path.isfile(wrapped))
    data_url = ("data:audio/wav;base64," +
                base64.b64encode(b"RIFF" + b"\x24\x00\x00\x00WAVEfmt " + b"\0" * 64).decode())
    wav_path = await inst._cache_inline_audio(ev.session.sid, data_url, name="voice")
    check("data URL 能落盘并按内容推断扩展名",
          bool(wav_path) and wav_path.endswith(".wav"), str(wav_path))
    await inst.terminate()


async def segment_flow(root):
    """音频会话的时间段/追问必须走音频链路，不能误入视频抽帧。"""
    inst, mm = sc.build_plugin(str(root / "seg"), {"notice_coalesce_sec": 0,
                                                   "max_parallel_per_chat": 3})
    inst.ctx.publish_notice = lambda sid, chain, is_mentioned=True: sc._fake_notice(
        [], sid, chain)
    inst._profiles = [llm_proxy.ModelProfile(
        group=1, enabled=True, name="mimo", api_base="https://x/v1", api_key="k",
        mode="native", priority=1, max_video_sec=600, label="M")]
    inst.other_cache_dir = str(root / "seg_cache")
    os.makedirs(inst.other_cache_dir, exist_ok=True)
    src = make_audio(root / "long.mp3", 6)
    sid = "qq:gm:seg"
    sess = mm.VideoSession("sess_audio", sid, "audio", str(src))
    sess.duration = 6.0
    sess.analysis = "之前的结论"
    sess.analysis_model = "M (audio)"
    inst._register_session(sess, sid)

    calls = []

    async def fake_native(profile, path, question, prompt, **kw):
        calls.append((path, question))
        return "片段回答"

    inst._audio_analyze.__globals__["analyze_audio_native"] = fake_native
    inst._segment_analyze = lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("音频会话不能走视频抽帧"))

    task = types.SimpleNamespace(sid=sid, task_id="V1", session_id="")
    r = await inst._execute(task, "segment", sess=sess, question="这段说了什么",
                            segs=[(1.0, 3.0)])
    check("音频时间段走音频链路（不误入抽帧）", "音频分析完成" in r, r[:80])
    check("音频时间段真的调用了模型", bool(calls), str(calls)[:100])

    calls.clear()
    chat_calls2 = []

    async def fake_chat2(profile, path, messages):
        chat_calls2.append((path, messages))
        return "片段回答"

    inst._audio_followup.__globals__["analyze_audio_chat"] = fake_chat2
    r2 = await inst._followup(sess, "再详细点")
    _m2 = chat_calls2[0][1] if chat_calls2 else []
    check("音频追问走会话级 messages（含历史 assistant + 本次问题）",
          bool(chat_calls2) and any(m.get("role") == "assistant" for m in _m2)
          and _m2[-1].get("content") == "再详细点", str(_m2)[:200])
    check("音频追问返回结果", "片段回答" in r2, repr(r2[:80]))
    await inst.terminate()


def main():
    root = tempfile.mkdtemp(prefix="vc_audio_")
    root_path = Path(root)
    try:
        proxy_checks()
        request_shape(root_path)
        asyncio.run(audio_primitives(root_path))
        asyncio.run(plugin_flow(root_path))
        asyncio.run(segment_flow(root_path))
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("\n" + "=" * 60)
    print(f"通过 {len(PASS)} / 失败 {len(FAIL)}")
    if FAIL:
        print("失败项：")
        for f in FAIL:
            print("  ✗", f)
    print("=" * 60)
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
