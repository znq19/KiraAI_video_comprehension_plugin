"""v1.20.0 性能/并行/传输链 回归（离线：回环 HTTP + 假客户端，不访问外网）

覆盖：
  A. 抽帧：nokey 扫描、真场景检测解析、三级选帧、并发抽取、make_grids=False
  B. 压缩：frames 不压、native ≤上限不压、>上限才压
  C. B站：Range 并行下载（回环 Range 服务器）、不支持 Range 回退单流、TTL 缓存、音频流
  D. 转写：分段切点/偏移合并/失败回退、bili 键复用、时间段分析不重跑 ASR
  E. native 传输链：base64 → 直链 → 上传 → 压缩；懒抽帧补算；追问按需补图
  F. 上传：默认只 litterbox、熔断
  G. llm_proxy：重试、假成功校验、Gemini 中转自动适配
  H. 配置：新键默认值、schema 对齐、旧键兼容
"""
import asyncio
import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import selfcheck as sc
import video_processor as vp
import bili_dl
import llm_proxy
import video_host

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(("✓" if cond else "✗"), name, ("" if cond else f" <-- {detail}"))


def make_video(path: Path, seconds=2, size="96x96", rate=6):
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", f"testsrc=size={size}:rate={rate}",
        "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=16000",
        "-t", str(seconds), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path),
    ], check=True, timeout=60)
    return path


# ── A. 抽帧 ───────────────────────────────────────────────────

async def frame_checks(root):
    print("\n── A. 抽帧（nokey / 场景 / 选帧 / 并发） ──")
    picks = vp._pick_frame_times(0, 100, 10, iframe_ts=[1, 10, 20, 30, 40, 50, 60, 70, 80, 90],
                                 scene_ts=[5, 25, 45, 65, 85])
    srcs = [p[2] for p in picks]
    check("三级选帧：场景帧被选中", "scene" in srcs, str(srcs))
    check("三级选帧：I 帧被选中", "ifr" in srcs, str(srcs))
    check("三级选帧：均匀补帧补满", len(picks) == 10 and "uniform" in srcs, str(len(picks)))
    check("三级选帧：场景帧不超过 1/3", srcs.count("scene") <= 10 // 3 + 1, str(srcs))
    check("三级选帧：时间升序", [p[0] for p in picks] == sorted(p[0] for p in picks))
    check("三级选帧：不越界", all(0 <= p[0] <= 100 for p in picks))

    fake_out = ("frame:0    pts:65666   pts_time:4.10412\nlavfi.scene_score=0.842405\n"
                "frame:1    pts:192192  pts_time:12.012\nlavfi.scene_score=0.541423\n")
    orig_run = vp.run_subprocess

    async def fake_run(cmd, timeout=0):
        if any("scene" in str(c) for c in cmd):
            return types.SimpleNamespace(returncode=0, stdout=fake_out, stderr="")
        return await orig_run(cmd, timeout=timeout)

    vp.run_subprocess = fake_run
    try:
        sc_list = await vp.detect_scenes("x.mp4", 0.3)
    finally:
        vp.run_subprocess = orig_run
    check("detect_scenes 解析 pts_time + scene_score",
          len(sc_list) == 2 and abs(sc_list[0][0] - 4.10412) < 1e-3
          and abs(sc_list[1][1] - 0.541423) < 1e-6, str(sc_list))

    seen_cmd = {}

    async def spy_run(cmd, timeout=0):
        if "ffprobe" in str(cmd[0]) and "cmd" not in seen_cmd:
            seen_cmd["cmd"] = list(cmd)
        return await orig_run(cmd, timeout=timeout)

    src = make_video(root / "scan.mp4", seconds=2)
    vp.run_subprocess = spy_run
    try:
        frames = await vp._scan_all_frames(str(src))
    finally:
        vp.run_subprocess = orig_run
    check("_scan_all_frames 优先用 -skip_frame nokey",
          "-skip_frame" in seen_cmd.get("cmd", []) and "nokey" in seen_cmd.get("cmd", []),
          str(seen_cmd.get("cmd")))
    check("nokey 扫描拿到 I 帧", len(frames) >= 1 and all(f[1] == "I" for f in frames), str(frames[:3]))

    out_dir = root / "ef"
    got = await vp.extract_frames(str(src), target_frames=6, out_dir=str(out_dir))
    check("extract_frames 抽到目标帧数", len(got) == 6, f"n={len(got)}")
    check("extract_frames 帧文件都真实存在", all(os.path.isfile(f["path"]) for f in got))
    check("extract_frames 不再使用旧启发式（无 _calc_scene_scores）",
          not hasattr(vp, "_calc_scene_scores"))

    vp_src = open(os.path.join(ROOT, "video_processor.py"), encoding="utf-8").read()
    check("抽帧并发（Semaphore + gather）",
          "asyncio.Semaphore" in vp_src and "asyncio.gather(*[_one(" in vp_src)
    check("抽帧结果按时间排序", [f["timestamp"] for f in got] == sorted(f["timestamp"] for f in got))

    r = await vp.process_video(str(src), work_dir=str(root / "pv_nogrid"),
                               skip_compress=True, make_grids=False)
    check("process_video(make_grids=False) 不抽帧",
          r["status"] == "ok" and r["total_frames"] == 0 and r["grids_base64"] == []
          and r["grid_count"] == 0, json.dumps({k: r.get(k) for k in ("status", "total_frames", "grid_count")}))
    check("process_video(make_grids=False) 仍返回时长/路径",
          r["duration"] > 0 and r["compressed_path"] == str(src))


# ── B. 压缩策略 ───────────────────────────────────────────────

async def compress_checks(root):
    print("\n── B. 压缩策略 ──")
    src = make_video(root / "cmp.mp4", seconds=2)
    calls = []
    orig = vp.compress_video

    async def spy(inp, out, **kw):
        calls.append((str(inp), str(out)))
        return await orig(inp, out, **kw)

    vp.compress_video = spy
    try:
        r = await vp.process_video(str(src), work_dir=str(root / "c1"),
                                   skip_compress=True, make_grids=False)
        check("frames 模式默认不压缩", len(calls) == 0 and r["status"] == "ok")
        r2 = await vp.process_video(str(src), work_dir=str(root / "c2"),
                                    skip_compress=False, skip_compress_if_under_mb=20,
                                    make_grids=False)
        check("native ≤上限不压缩", len(calls) == 0 and r2["status"] == "ok")
        r3 = await vp.process_video(str(src), work_dir=str(root / "c3"),
                                    skip_compress=False, skip_compress_if_under_mb=0.0001,
                                    make_grids=False)
        check("native >上限才压缩", len(calls) == 1 and r3["status"] == "ok")
    finally:
        vp.compress_video = orig


# ── C. B站：Range 并行下载 / TTL 缓存 ─────────────────────────

class _RangeHandler(http.server.BaseHTTPRequestHandler):
    PAYLOAD = bytes(i % 251 for i in range(300 * 1024))

    def log_message(self, *a):
        return

    def do_GET(self):
        rng = self.headers.get("Range")
        data = self.PAYLOAD
        if rng and rng.startswith("bytes="):
            spec = rng.split("=", 1)[1]
            a, _, b = spec.partition("-")
            start = int(a)
            end = int(b) if b else len(data) - 1
            chunk = data[start:end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class _NoRangeHandler(_RangeHandler):
    def do_GET(self):
        data = self.PAYLOAD
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def _serve(handler):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, th


async def bili_checks(root):
    print("\n── C. B站：Range 并行下载 / 缓存 ──")
    srv, th = _serve(_RangeHandler)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        req = bili_dl._Requester("", 30.0, "auto", parallel_parts=6)
        dest = root / "range.bin"
        await req.stream(base + "/f", dest)
        check("Range 并行下载字节一致",
              dest.read_bytes() == _RangeHandler.PAYLOAD and not Path(str(dest) + ".part").exists(),
              f"size={dest.stat().st_size}")
        check("Range 分片目录已清理", not Path(str(dest) + ".part.parts").exists())

        req0 = bili_dl._Requester("", 30.0, "auto")
        dest0 = root / "single.bin"
        await req0.stream(base + "/f", dest0)
        check("未开并行时仍走单流", dest0.read_bytes() == _RangeHandler.PAYLOAD)
    finally:
        srv.shutdown(); srv.server_close(); th.join(timeout=3)

    srv2, th2 = _serve(_NoRangeHandler)
    base2 = f"http://127.0.0.1:{srv2.server_address[1]}"
    try:
        req = bili_dl._Requester("", 30.0, "auto", parallel_parts=6)
        dest = root / "norange.bin"
        await req.stream(base2 + "/f", dest)
        check("不支持 Range 时回退单流", dest.read_bytes() == _NoRangeHandler.PAYLOAD)
    finally:
        srv2.shutdown(); srv2.server_close(); th2.join(timeout=3)

    calls = []
    orig_get = bili_dl._Requester.get_json

    async def fake_get_json(self, url, params=None):
        calls.append(url)
        return {"code": 0, "data": {"cid": 7, "title": "T", "duration": 12, "desc": "",
                                     "owner": {"mid": 1}, "pic": ""}}

    bili_dl._Requester.get_json = fake_get_json
    bili_dl._CACHE.clear()
    try:
        a = await bili_dl.get_bili_info("BV1cacheTEST", "ck")
        b = await bili_dl.get_bili_info("BV1cacheTEST", "ck")
        check("get_bili_info 命中 TTL 缓存（只打 1 次接口）",
              len(calls) == 1 and a["cid"] == b["cid"] == 7, f"calls={len(calls)}")
        await bili_dl.get_bili_info("BV1cacheTEST", "other-cookie")
        check("不同 cookie 不共用缓存", len(calls) == 2, f"calls={len(calls)}")
        bili_dl._CACHE.clear()
        bili_dl._CACHE["x"] = (time.time() - 999, {"v": 1})
        check("过期缓存不复用", bili_dl._cache_get("x") is None)
    finally:
        bili_dl._Requester.get_json = orig_get
        bili_dl._CACHE.clear()

    seen = {}
    orig_req_cls = bili_dl._Requester
    orig_direct = bili_dl.get_bili_direct_url
    tiny = make_video(root / "bili_tiny.mp4", seconds=1)

    class FakeReq:
        def __init__(self, *a, **k):
            seen["kw"] = k

        async def get_json(self, url, params=None):
            return {"code": 0, "data": {"dash": {"video": [
                {"height": 360, "baseUrl": "V", "bandwidth": 1}], "audio": []}}}

        async def stream(self, url, fpath):
            await asyncio.to_thread(shutil.copyfile, tiny, fpath)

    async def fake_direct(*a, **k):
        return "LOW", 32, 0

    bili_dl._Requester = FakeReq
    bili_dl.get_bili_direct_url = fake_direct
    try:
        outd = root / "bvidl"; outd.mkdir()
        await bili_dl.download_bili_video("BV1par", outd, info={"duration": 1, "cid": 1, "title": "t"},
                                          quality="low", max_seconds=60, parallel_parts=9)
        check("download_bili_video 透传 parallel_parts",
              seen.get("kw", {}).get("parallel_parts") == 9, str(seen))
    finally:
        bili_dl._Requester = orig_req_cls
        bili_dl.get_bili_direct_url = orig_direct


# ── D. 转写（分段并发 / 缓存键 / 复用） ───────────────────────

async def transcript_checks(root):
    print("\n── D. 转写：分段并发 / bili 键 / 时间段复用 ──")
    inst, mm = sc.build_plugin(str(root / "t"), {})
    inst.other_cache_dir = str(root / "t" / "cache"); os.makedirs(inst.other_cache_dir, exist_ok=True)
    inst.bili_cache_dir = str(root / "t" / "bcache"); os.makedirs(inst.bili_cache_dir, exist_ok=True)
    inst.audio_enabled = True
    inst.audio_base_url = "https://asr.invalid/v1"
    inst.audio_model = "fake"
    inst.audio_chunk_parallel = True
    inst.audio_chunk_sec = 60

    speech = [(0.0, 100.0), (104.0, 200.0), (205.0, 300.0)]
    cuts = inst._chunk_cut_points(speech, 300.0, 3)
    check("切点落在静音段内（101-104 / 201-205）",
          len(cuts) == 2 and 100 <= cuts[0] <= 104 and 200 <= cuts[1] <= 205, str(cuts))

    wav = root / "t" / "a.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    "sine=frequency=440:sample_rate=16000", "-t", "6", str(wav)], check=True, timeout=30)
    calls = []

    async def fake_asr(path, base, key, model, **kw):
        calls.append(path)
        await asyncio.sleep(0.05)
        return {"segments": [{"start": 0.0, "end": 1.0, "text": "x"}], "text": "x", "source": "segments"}

    orig_asr = mm.asr_transcribe
    mm.asr_transcribe = fake_asr
    wk = root / "t" / "wk"; wk.mkdir(exist_ok=True)
    try:
        segs = await inst._transcribe_chunked(str(wav), 6.0, [(0.0, 6.0)], str(wk))
    finally:
        mm.asr_transcribe = orig_asr
    check("分段转写返回按时间排序的段", bool(segs) and
          [s["start"] for s in segs] == sorted(s["start"] for s in segs), str(segs[:4]))

    async def boom(*a, **k):
        raise RuntimeError("chunk fail")

    mm.asr_transcribe = boom
    try:
        res = await inst._transcribe_chunked(str(wav), 6.0, [(0.0, 6.0)], str(wk))
    finally:
        mm.asr_transcribe = orig_asr
    check("任一分段失败 → 返回 None（回退整段识别）", res is None, str(res))

    k1 = inst._transcript_key_for("/tmp/a.mp4", "BV1x", 123)
    k2 = inst._transcript_key_for("/tmp/b.mp4", "BV1x", 123)
    k3 = inst._transcript_key_for("/tmp/a.mp4")
    check("bili 转写键按 bvid+cid 稳定", k1 == k2 and k1 != k3 and len(k1) == 16)

    used = {"chunk": 0, "single": 0}
    inst2, mm2 = sc.build_plugin(str(root / "t2"), {})
    inst2.other_cache_dir = str(root / "t2" / "cache"); os.makedirs(inst2.other_cache_dir, exist_ok=True)
    inst2.audio_enabled = True; inst2.audio_base_url = "https://asr.invalid/v1"; inst2.audio_model = "m"
    inst2.audio_chunk_parallel = True; inst2.audio_chunk_sec = 60
    vid = make_video(root / "t2" / "v.mp4", seconds=3)

    async def fake_extract(src, dst, **kw):
        Path(dst).write_bytes(b"RIFF")
        return dst

    async def fake_detect(*a, **k):
        return [(0.0, 200.0)], 200.0      # ≥ 2×audio_chunk_sec → 走分段

    async def fake_single(*a, **k):
        used["single"] += 1
        return {"text": "s", "segments": [{"start": 0, "end": 3, "text": "s"}], "source": "segments"}

    async def fake_chunked(self, wavp, total, speech, work):
        used["chunk"] += 1
        return [{"start": 0.0, "end": 1.5, "text": "c"}, {"start": 1.5, "end": 3.0, "text": "d"}]

    mm2.extract_audio = fake_extract
    mm2.detect_speech_ranges = fake_detect
    mm2.asr_transcribe = fake_single
    inst2._transcribe_chunked = types.MethodType(fake_chunked, inst2)
    data = await inst2._build_transcript(str(vid))
    check("长音频默认走分段并发", used["chunk"] == 1 and used["single"] == 0 and len(data.get("segments", [])) == 2,
          str(used))
    used["chunk"] = used["single"] = 0
    inst2.audio_chunk_parallel = False
    try:
        os.remove(inst2._transcript_path(inst2._transcript_key(str(vid))))
    except OSError:
        pass
    await inst2._build_transcript(str(vid))
    check("audio_chunk_parallel=False → 单次识别", used["single"] == 1 and used["chunk"] == 0, str(used))


# ── E. native 传输链 / 懒抽帧 / 追问补图 ────────────────────

async def native_chain_checks(root):
    print("\n── E. native 传输链 / 懒抽帧 / 追问补图 ──")
    inst, mm = sc.build_plugin(str(root / "e"), {})
    inst.other_cache_dir = str(root / "e" / "cache"); os.makedirs(inst.other_cache_dir, exist_ok=True)
    inst.upload_enabled = True
    inst.upload_hosts = ["https://litterbox.catbox.moe"]
    inst._upload_cache = {}
    inst.bili_direct_url = True
    inst.native_base64_max_mb = 20

    prof = types.SimpleNamespace(mode="native", name="m", label="L")
    v = make_video(root / "e" / "v.mp4", seconds=2)
    result = {"duration": 2.0, "total_frames": 0, "grid_count": 0, "scene_count": 0,
              "timestamps": [], "grids_base64": [], "compressed_path": str(v),
              "file_size_mb": 0.01, "compressed_size_mb": 0.01}

    calls = []

    async def fake_native(profile, path, q, prompt, video_url=None, duration=0):
        calls.append(video_url)
        return "ANS-" + ("base64" if video_url is None else "url")

    mm.analyze_native = fake_native
    orig_upload = mm.upload_to_any
    orig_direct = mm.get_bili_direct_url

    async def fake_upload(path, hosts, **kw):
        calls.append("UPLOAD")
        return "https://litter.example/x.mp4", hosts[0]

    async def fake_direct(*a, **k):
        calls.append("DIRECT")
        return "https://bilivideo.example/x.mp4", 16, 1000

    mm.upload_to_any = fake_upload
    mm.get_bili_direct_url = fake_direct
    try:
        ans, label, note, url = await inst._analyze_result(prof, result, [], "q", str(root / "e"))
        check("传输链 ①：≤上限先 base64", calls == [None] and "base64" in label and url == "",
              f"{calls} {label}")

        calls.clear()

        async def fail_base64(profile, path, q, prompt, video_url=None, duration=0):
            calls.append(video_url)
            if video_url is None:
                raise RuntimeError("base64 rejected")
            return "ANS-url"

        mm.analyze_native = fail_base64
        ans, label, note, url = await inst._analyze_result(prof, result, [], "q", str(root / "e"),
                                                           bili_bvid="BVx", bili_cid=1)
        check("传输链 ②：base64 失败 → 公网直连（B站直链）",
              calls[0] is None and calls[-1] == "https://bilivideo.example/x.mp4"
              and "B站直链" in label and url.startswith("https://bilivideo"), f"{calls} {label}")

        calls.clear()

        async def fail_until_upload(profile, path, q, prompt, video_url=None, duration=0):
            calls.append(video_url)
            if video_url is None or "bilivideo" in str(video_url):
                raise RuntimeError("nope")
            return "ANS-upload"

        mm.analyze_native = fail_until_upload
        ans, label, note, url = await inst._analyze_result(prof, result, [], "q", str(root / "e"),
                                                           bili_bvid="BVx", bili_cid=1)
        check("传输链 ③：直链失败 → 上传 URL", "UPLOAD" in calls and "native URL" in label
              and url.startswith("https://litter"), f"{calls} {label}")

        calls.clear()
        inst.native_base64_max_mb = 0.001
        compressed = []

        async def fake_compress(inp, out, **kw):
            compressed.append(str(out))
            Path(out).write_bytes(b"x" * 100)   # 压完远小于上限（1KB）
            return out

        mm.compress_video = fake_compress
        mm.analyze_native = fake_native
        ans, label, note, url = await inst._analyze_result(prof, result, [], "q", str(root / "e"))
        check("传输链 ④：>上限 → 压缩后 base64",
              bool(compressed) and calls == [None] and "base64" in label,
              f"{calls} {label} comp={compressed}")
    finally:
        mm.upload_to_any = orig_upload
        mm.get_bili_direct_url = orig_direct

    inst.native_base64_max_mb = 20
    result2 = dict(result, grids_base64=[], total_frames=0, grid_count=0)
    calls.clear()

    async def fail_all(profile, path, q, prompt, video_url=None, duration=0):
        raise RuntimeError("native down")

    frames_seen = {}

    async def fake_frames(profile, grids, meta, q, prompt):
        frames_seen["n"] = len(grids)
        return "FRAMES-OK"

    mm.analyze_native = fail_all
    mm.analyze_frames = fake_frames
    ans, label, note, url = await inst._analyze_result(prof, result2, [], "q", str(root / "e"))
    check("native 失败 → 懒抽帧现算拼图再降级 frames",
          ans == "FRAMES-OK" and "native→frames" in label and frames_seen.get("n", 0) >= 1
          and "原生视频模式失败" in note, f"{ans} {label} {frames_seen}")

    inst2, mm2 = sc.build_plugin(str(root / "e2"), {})
    inst2.other_cache_dir = str(root / "e2" / "cache"); os.makedirs(inst2.other_cache_dir, exist_ok=True)
    sess = mm2.VideoSession("s9", "sid", "local", str(v))
    sess.duration = 2.0
    sess.compressed_path = str(v)
    sess.analysis = "old"
    sess.grids_base64 = []
    ok = await inst2._ensure_session_grids(sess)
    check("追问按需补算拼图（native 懒抽帧会话）",
          ok and len(sess.grids_base64) >= 1 and sess.total_frames >= 1,
          f"ok={ok} grids={len(sess.grids_base64)}")


# ── F. 上传：默认 host / 熔断 ─────────────────────────────────

async def upload_checks(root):
    print("\n── F. 上传：默认只 litterbox / 熔断 ──")
    check("DEFAULT_HOSTS 只留 litterbox", video_host.DEFAULT_HOSTS == ["https://litterbox.catbox.moe"],
          str(video_host.DEFAULT_HOSTS))
    schema = json.loads(open(os.path.join(ROOT, "schema.json"), encoding="utf-8").read())
    check("schema upload_hosts 默认只剩 litterbox",
          schema["section_upload"]["fields"]["upload_hosts"]["default"] == ["https://litterbox.catbox.moe"])

    video_host._CIRCUIT.clear()
    orig = video_host.upload_file
    tries = []

    async def failing(path, host, **kw):
        tries.append(host)
        raise video_host.UploadError("boom")

    video_host.upload_file = failing
    try:
        f = root / "u.bin"; f.write_bytes(b"x" * 100)
        for _ in range(2):
            try:
                await video_host.upload_to_any(str(f), ["https://litterbox.catbox.moe"])
            except video_host.UploadError:
                pass
        check("上传失败后熔断（第二次不再尝试）", len(tries) == 1, f"tries={len(tries)}")
        video_host._CIRCUIT.clear()
    finally:
        video_host.upload_file = orig
    check("connect 超时收紧（≤8s）", video_host.CONNECT_TIMEOUT <= 8 and video_host.MAX_UPLOAD_SEC <= 120,
          f"{video_host.CONNECT_TIMEOUT}/{video_host.MAX_UPLOAD_SEC}")


# ── G. llm_proxy：重试 / 假成功 / Gemini 适配 ───────────────

async def llm_checks(root):
    print("\n── G. llm_proxy：重试 / 假成功 / Gemini 适配 ──")
    try:
        llm_proxy._check_video_tokens(319, 20)
        bad = False
    except llm_proxy.NativeCallError:
        bad = True
    check("假成功校验：319 tokens / 20s 被判丢视频", bad)
    llm_proxy._check_video_tokens(2109, 20)
    llm_proxy._check_video_tokens(None, 20)
    llm_proxy._check_video_tokens(30015, 360)
    check("假成功校验：正常 token 不误报", True)

    n = {"i": 0}

    class Transient(Exception):
        status_code = 502

    async def flaky():
        n["i"] += 1
        if n["i"] < 3:
            raise Transient("All available accounts exhausted")
        return "OK"

    t0 = time.time()
    r = await llm_proxy._with_retry(flaky, attempts=3, base_delay=0.05)
    check("瞬时错误（502）自动重试", r == "OK" and n["i"] == 3 and time.time() - t0 < 2)

    n2 = {"i": 0}

    async def no_retry():
        n2["i"] += 1
        raise ValueError("400 invalid")

    try:
        await llm_proxy._with_retry(no_retry, attempts=3, base_delay=0.01)
        raised = False
    except ValueError:
        raised = True
    check("非瞬时错误不重试", raised and n2["i"] == 1)

    llm_proxy._NATIVE_PATH_HINT.clear()
    prof = llm_proxy.ModelProfile(group=1, enabled=True, name="gemini-x-relay",
                                  api_base="https://relay.example/v1", api_key="k",
                                  mode="native", priority=1, max_video_sec=60)
    order = []
    orig_o, orig_g = llm_proxy._openai_native_call, llm_proxy._gemini_native_call

    async def fake_o(*a, **k):
        order.append("openai")
        return "O", 2000

    async def fake_g(*a, **k):
        order.append("gemini")
        return "G", 2000

    llm_proxy._openai_native_call, llm_proxy._gemini_native_call = fake_o, fake_g
    try:
        v = make_video(root / "g.mp4", seconds=2)
        a1 = await llm_proxy.analyze_native(prof, str(v), "q", "p", duration=20)
        check("Gemini 中转默认先试 OpenAI 兼容 video_url", a1 == "O" and order == ["openai"], str(order))
        order.clear()
        await llm_proxy.analyze_native(prof, str(v), "q", "p", duration=20)
        check("成功路径被记住（下次直接走它）", order == ["openai"], str(order))

        order.clear()

        async def fake_o_fake(*a, **k):
            order.append("openai")
            return "HALLUCINATION", 319

        llm_proxy._openai_native_call = fake_o_fake
        a2 = await llm_proxy.analyze_native(prof, str(v), "q", "p", duration=20)
        check("假成功（tokens 过低）→ 自动换下一条路径", a2 == "G" and order == ["openai", "gemini"], str(order))
        order.clear()
        await llm_proxy.analyze_native(prof, str(v), "q", "p", duration=20)
        check("新成功路径覆盖记忆", order and order[0] == "gemini", str(order))
    finally:
        llm_proxy._openai_native_call, llm_proxy._gemini_native_call = orig_o, orig_g
        llm_proxy._NATIVE_PATH_HINT.clear()

    official = llm_proxy.ModelProfile(group=1, enabled=True, name="gemini-2.5-pro",
                                      api_base="https://generativelanguage.googleapis.com/v1beta/openai",
                                      api_key="k", mode="native", priority=1, max_video_sec=60)
    check("官方 Gemini 端点识别", llm_proxy._is_official_gemini(official) and llm_proxy._looks_gemini(official))
    check("中转端点不算官方", not llm_proxy._is_official_gemini(prof))
    check("Gemini 原生 URL 归一化（/v1 → /v1beta）",
          llm_proxy._gemini_url(prof).startswith("https://relay.example/v1beta/models/"), llm_proxy._gemini_url(prof))

    class _FakeResp:
        status_code = 429
        text = "rate limited"

    _raised = False
    try:
        llm_proxy._check_http_transient(_FakeResp())
    except Exception as _e:
        _raised = getattr(_e, "status_code", None) == 429 and llm_proxy._is_transient_error(_e)
    check("Gemini HTTP 429/5xx → 抛可重试错误（_with_retry 会退避重试）", _raised)

    # 官方 Gemini 端点：多轮追问走原生 generateContent（OpenAI 兼容层不吃 video_url）
    contents = llm_proxy._to_gemini_contents([
        {"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}},
            {"type": "text", "text": "首轮"}]},
        {"role": "assistant", "content": "结论"},
        {"role": "user", "content": "追问"},
    ])
    check("Gemini 对话：messages → contents（video inline_data + model 角色 + 多轮）",
          len(contents) == 3 and contents[0]["role"] == "user"
          and contents[0]["parts"][0] == {"inline_data": {"mime_type": "video/mp4", "data": "AAAA"}}
          and contents[1] == {"role": "model", "parts": [{"text": "结论"}]}
          and contents[2] == {"role": "user", "parts": [{"text": "追问"}]}, str(contents)[:200])
    gem_called = []

    async def fake_gem_chat(p, msgs):
        gem_called.append(msgs)
        return "GEMINI-CHAT"

    orig_gc = llm_proxy._gemini_chat_call
    llm_proxy._gemini_chat_call = fake_gem_chat
    try:
        out_g = await llm_proxy.analyze_chat(official, [{"role": "user", "content": "hi"}])
        check("官方 Gemini 的 analyze_chat 走原生 generateContent",
              out_g == "GEMINI-CHAT" and len(gem_called) == 1, str(out_g))
    finally:
        llm_proxy._gemini_chat_call = orig_gc

    cfg = {"section_model_1": {"enabled_1": True, "model_name_1": "m", "api_base_1": "x",
                               "api_key_1": "k", "mode_1": "native", "priority_1": 1,
                               "max_video_sec_1": 60}}
    p2 = llm_proxy.ModelProfile.from_cfg(cfg, 1)
    check("ModelProfile 不再限制 max_tokens（由模型默认）", not hasattr(p2, "max_tokens"))


# ── I. 缓存产物与清理上限覆盖 ────────────────────────────────

async def cleanup_coverage_checks():
    print("\n── I. 缓存产物都受清理上限约束 ──")
    tmp = tempfile.mkdtemp(prefix="v120_cleanup_")
    try:
        inst, mm = sc.build_plugin(tmp, {})
        d = os.path.join(tmp, "cache"); os.makedirs(d)

        def touch(rel, size=10, age=1):
            full = os.path.join(d, rel)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            if rel.endswith("/"):
                os.makedirs(full, exist_ok=True)
                open(os.path.join(full, "x.mp4"), "wb").write(b"x" * size)
            else:
                open(full, "wb").write(b"x" * size)
            t = time.time() - age
            os.utime(full, (t, t))

        for n in ("BV1a.mp4", "BV1a_audio.m4a", "BV1a_medium.mp4", "BV1a.mp4.part",
                  "BV1a.mp4.part.parts/", "BV1a_merge.mp4", "analysis_s_ab/",
                  "seg_1_ab/", "fup_ab/", "send_BV1a_x_1.mp4", ".asr_k1/",
                  ".transcripts/a.json", ".transcripts/b.json", ".ffmpeg/x"):
            touch(n)
        inst._asr_tasks.clear()
        want = {"BV1a.mp4", "BV1a_audio.m4a", "BV1a_medium.mp4", "BV1a.mp4.part",
                "BV1a.mp4.part.parts", "BV1a_merge.mp4", "analysis_s_ab", "seg_1_ab",
                "fup_ab", "send_BV1a_x_1.mp4", ".asr_k1",
                os.path.join(".transcripts", "a.json"), os.path.join(".transcripts", "b.json")}
        # max_files=1：除了最新的 1 个，其余都应被列出删除
        res = set(inst._scan_cache(d, 1, 100, "t"))
        check("清理覆盖：所有产物名都能被 _scan_cache 看到（_audio.m4a / analysis_* / _merge / .asr_* / .transcripts/*.json）",
              len(want - res) <= 1, f"missing={sorted(want - res)}")
        check("清理：.ffmpeg 始终豁免", ".ffmpeg" not in res)
        check("清理：bili_dl 合并临时文件用非隐藏名（崩溃遗留能被回收）",
              "BV1a_merge.mp4" in want and "BV1a_merge.mp4" in res)
        inst._asr_tasks["k1"] = asyncio.create_task(asyncio.sleep(30))
        prot = inst._active_cache_entries()
        check("清理保护：活动 ASR 的 .asr_* 与 .transcripts 文件受保护",
              ".asr_k1" in prot and os.path.join(".transcripts", "k1.json") in prot)
        inst._asr_tasks["k1"].cancel()
        inst._asr_tasks.clear()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ── J. 会话级追问（messages 历史 / need_frames / 音频） ──────

async def session_followup_checks(root):
    print("\n── J. 会话级追问（首轮媒体重放 / need_frames 补帧 / 音频） ──")
    inst, mm = sc.build_plugin(str(root / "j"), {})
    inst.max_session_per_user = 50        # 本测试在同一 sid 下建多个会话，别触发 LRU 淘汰
    inst.other_cache_dir = str(root / "j" / "cache"); os.makedirs(inst.other_cache_dir, exist_ok=True)
    inst._profiles = [llm_proxy.ModelProfile(group=1, enabled=True, name="m",
                        api_base="https://x/v1", api_key="k", mode="frames", priority=1,
                        max_video_sec=600, label="M")]
    v = make_video(root / "j" / "v.mp4", seconds=2)

    calls = []

    async def fake_chat(profile, messages):
        calls.append(messages)
        return "答复"

    mm.analyze_chat = fake_chat
    inst._followup.__globals__["analyze_chat"] = fake_chat

    # ① native 会话：首轮视频（base64）在历史里原样重放
    sess = mm.VideoSession("sj", "sid", "local", str(v))
    sess.duration = 2.0
    sess.analysis = "首轮结论"
    sess.first_question = "请完整分析这段视频"
    sess.transcript_doc = "【视频语音转写】\n[00:00.000 → 00:02.000] 你好"
    sess.compressed_path = str(v)
    sess.grids_base64 = []
    sess.first_media_kind = "native"; sess.first_media_mode = "base64"
    inst._register_session(sess, "sid")

    r = await inst._followup(sess, "他说了什么")
    m = calls[-1]
    c0 = m[0].get("content") if m else None
    check("追问 messages：首轮 user 带原媒体(video_url)+文本；assistant=首轮结论；无 system",
          len(m) == 3 and m[0]["role"] == "user" and isinstance(c0, list)
          and c0[0].get("type") == "video_url"
          and c0[0]["video_url"]["url"].startswith("data:video/mp4;base64,")
          and c0[-1].get("type") == "text"
          and "视频语音转写" in c0[-1]["text"] and "请完整分析这段视频" in c0[-1]["text"]
          and m[1] == {"role": "assistant", "content": "首轮结论"}
          and m[2] == {"role": "user", "content": "他说了什么"}
          and all(x.get("role") != "system" for x in m), str(m)[:200])
    check("追问：默认不额外抽帧（grids 仍为空）", sess.grids_base64 == [] and "答复" in r)

    r2 = await inst._followup(sess, "这段画面", need_frames=True, frame_ranges=[(0.0, 1.0)])
    check("need_frames 追问返回结果", "答复" in r2, r2[:60])
    m2 = calls[-1]
    last = m2[-1]
    check("need_frames=true + 范围 → 只抽该段的补充帧（附在本次 user 消息）",
          isinstance(last.get("content"), list)
          and any(p.get("type") == "image_url" for p in last["content"])
          and last["content"][-1].get("type") == "text"
          and last["content"][-1]["text"] == "这段画面", str(last)[:200])
    check("history 自动带上（上一轮问答在 messages；首轮媒体仍在）",
          [x["role"] for x in m2] == ["user", "assistant", "user", "assistant", "user"]
          and isinstance(m2[0].get("content"), list)
          and any(x.get("role") == "assistant" and x.get("content") == "答复" for x in m2),
          str([x.get("role") for x in m2]))

    # ② frames 会话：首轮拼图在历史里
    fv = make_video(root / "j" / "fv.mp4", seconds=2)
    fsess = mm.VideoSession("sf", "sid", "local", str(fv))
    fsess.duration = 2.0; fsess.analysis = "帧结论"; fsess.first_question = "请完整分析这段视频"
    fsess.compressed_path = str(fv)
    fsess.grids_base64 = ["data:image/jpeg;base64,AAAA"]
    fsess.first_media_kind = "frames"; fsess.first_media_mode = "frames"
    inst._register_session(fsess, "sid")
    calls.clear()
    await inst._followup(fsess, "画面里有什么")
    mf = calls[-1]
    check("frames 会话：首轮拼图（image_url）在历史里",
          isinstance(mf[0].get("content"), list)
          and any(p.get("type") == "image_url" for p in mf[0]["content"]),
          str(mf[0])[:160])

    # ③ native 重放方式跟随首轮：direct → B站直链；upload → host_url
    dsess = mm.VideoSession("sd", "sid", "bilibili", "https://www.bilibili.com/video/BVx")
    dsess.duration = 2.0; dsess.analysis = "直链结论"; dsess.first_question = "q"
    dsess.bvid = "BVx"; dsess.cid = 1; dsess.compressed_path = str(v)
    dsess.first_media_kind = "native"; dsess.first_media_mode = "direct"
    inst._register_session(dsess, "sid")
    orig_direct = mm.get_bili_direct_url

    async def fake_direct(*a, **k):
        return "https://bilivideo.example/x.mp4", 16, 1000

    mm.get_bili_direct_url = fake_direct
    try:
        calls.clear()
        await inst._followup(dsess, "q2")
        md = calls[-1]
        check("native 重放跟随首轮方式：direct → video_url 用 B站直链",
              md[0]["content"][0]["video_url"]["url"] == "https://bilivideo.example/x.mp4",
              str(md[0])[:160])
    finally:
        mm.get_bili_direct_url = orig_direct

    usess = mm.VideoSession("su", "sid", "local", str(v))
    usess.duration = 2.0; usess.analysis = "上传结论"; usess.first_question = "q"
    usess.compressed_path = str(v); usess.host_url = "https://litter.example/up.mp4"
    usess.first_media_kind = "native"; usess.first_media_mode = "upload"
    inst._register_session(usess, "sid")
    calls.clear()
    await inst._followup(usess, "q2")
    mu = calls[-1]
    check("native 重放跟随首轮方式：upload → video_url 用 host_url",
          mu[0]["content"][0]["video_url"]["url"] == "https://litter.example/up.mp4",
          str(mu[0])[:160])

    # ④ 音频会话：无 system；首轮文字 + 结论 + 追问（音频由 analyze_audio_chat 附在最后一条 user）
    wav = root / "j" / "a.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    "sine=frequency=440:sample_rate=16000", "-t", "1", str(wav)],
                   check=True, timeout=30)
    asess = mm.VideoSession("sa", "sid", "audio", str(wav))
    asess.duration = 1.0
    asess.analysis = "音频结论"
    asess.first_question = "请分析这段音频"
    asess.doc_context = "【音频理解】以下是一段音频：\n总时长: 1.0秒"
    acalls = []

    async def fake_achat(profile, path, messages):
        acalls.append((path, messages))
        return "音频答复"

    inst._audio_followup.__globals__["analyze_audio_chat"] = fake_achat
    ra = await inst._followup(asess, "说了什么")
    am = acalls[-1][1] if acalls else []
    check("音频追问：无 system；首轮文字 + 结论 + 追问",
          len(am) == 3 and am[0]["role"] == "user" and isinstance(am[0]["content"], str)
          and "音频" in am[0]["content"]
          and am[1] == {"role": "assistant", "content": "音频结论"}
          and am[-1] == {"role": "user", "content": "说了什么"}, str(am)[:200])
    check("音频追问返回结果", "音频答复" in ra, ra[:60])

    # ⑥ AI 总结会话（kind=none + bvid）：追问时按需补拼图 → 同样带帧
    nsess = mm.VideoSession("sn2", "sid", "bilibili", "https://www.bilibili.com/video/BVx")
    nsess.duration = 2.0; nsess.analysis = "AI总结结论"; nsess.first_question = "请分析这个视频"
    nsess.bvid = "BVx"; nsess.cid = 1
    nsess.first_media_kind = "none"; nsess.first_media_mode = "none"
    inst._register_session(nsess, "sid")
    orig_ensure = inst._ensure_session_grids

    async def fake_ensure(s):
        s.grids_base64 = ["data:image/jpeg;base64,AAAA"]
        return True

    inst._ensure_session_grids = fake_ensure
    try:
        calls.clear()
        await inst._followup(nsess, "画面里有什么")
        mn = calls[-1]
        check("AI 总结会话（kind=none + bvid）追问 → 按需补拼图并带帧",
              isinstance(mn[0].get("content"), list)
              and any(p.get("type") == "image_url" for p in mn[0]["content"]),
              str(mn[0])[:160])
    finally:
        inst._ensure_session_grids = orig_ensure

    # ⑦ 重新发起首轮分析 → 历史对话重置（旧追问轮次不再进 messages）
    orig_native = mm.analyze_native
    inst._profiles[0].mode = "native"

    async def fake_native2(profile, path, q, prompt, video_url=None, duration=0):
        return "RE-ANS"

    mm.analyze_native = fake_native2
    try:
        hist_sess = mm.VideoSession("s_hist", "sid", "local", str(v))
        hist_sess.duration = 2.0
        hist_sess.analysis = "旧结论"
        hist_sess.add_turn("旧问题", "旧回答")
        inst._sessions["s_hist"] = hist_sess
        inst._sid_sessions.setdefault("sid", []).append("s_hist")
        await inst._vision("s_hist", "sid", "local", str(v), "", "再分析一次")
        check("重新发起首轮分析 → 历史对话重置（旧追问轮次清空）",
              hist_sess.history == [] and "RE-ANS" in (hist_sess.analysis or ""),
              str(hist_sess.history)[:80])
    finally:
        mm.analyze_native = orig_native
        inst._profiles[0].mode = "frames"

    # ⑧ 跨会话 / 子代理可用 session_id
    class _OtherEv:
        def __init__(self):
            self.session = types.SimpleNamespace(sid="qq:dm:other")
            self.adapter = types.SimpleNamespace(name="qq", platform="QQ")
            self.message = types.SimpleNamespace(message_id="m", chain=[])
    rr = await inst._tool_analyze(_OtherEv(), session_id="sj", question="跨会话追问")
    check("跨会话/子代理用 session_id 可用（只要求 id 唯一，不按聊天限制）",
          "不属于当前会话" not in rr and ("答复" in rr or "🤖" in rr), rr[:120])
    check("跨会话追问不登记进对方 sid 的会话表（不动它的 LRU 上限）",
          "sj" not in inst._sid_sessions.get("qq:dm:other", []),
          str(inst._sid_sessions.get("qq:dm:other")))


# ── H. 配置默认值 / schema 对齐 ──────────────────────────────

def config_checks():
    print("\n── H. 配置默认值 / schema 对齐 ──")
    tmp = tempfile.mkdtemp(prefix="vc_cfg_")
    try:
        inst, mm = sc.build_plugin(tmp, {})
        check("默认 native_lazy_frames=True", inst.native_lazy_frames is True)
        check("默认 scene_detect=True", inst.scene_detect is True)
        check("默认 compress_before_frames=False", inst.compress_before_frames is False)
        check("默认 audio_chunk_parallel=True", inst.audio_chunk_parallel is True)
        check("默认 audio_chunk_sec=60", inst.audio_chunk_sec == 60)
        check("默认 native_base64_max_mb=20", inst.native_base64_max_mb == 20)
        check("默认 bili_download_parallel_parts=12", inst.bili_download_parallel_parts == 12)

        inst2, _ = sc.build_plugin(tmp + "/2", {})
        inst2._load_cfg({
            "section_basic": {"enabled": True, "video_analysis_enabled": True,
                              "native_lazy_frames": False},
            "section_upload": {"upload_compress_over_mb": 30},
            "section_frame": {"scene_detect": False, "compress_before_frames": True},
            "section_audio": {"audio_chunk_parallel": False, "audio_chunk_sec": 0},
        })
        check("旧键 upload_compress_over_mb 已废弃（不再读取，用默认 20）",
              inst2.native_base64_max_mb == 20, str(inst2.native_base64_max_mb))
        check("新键可关闭", inst2.scene_detect is False and inst2.compress_before_frames is True
              and inst2.audio_chunk_parallel is False and inst2.audio_chunk_sec == 0
              and inst2.native_lazy_frames is False)

        schema = json.loads(open(os.path.join(ROOT, "schema.json"), encoding="utf-8").read())
        sf = schema["section_frame"]["fields"]
        sa = schema["section_audio"]["fields"]
        su = schema["section_upload"]["fields"]
        sb = schema["section_basic"]["fields"]
        sm = schema["section_model_1"]["fields"]
        check("schema 含全部新键",
              "scene_detect" in sf and "compress_before_frames" in sf
              and "audio_chunk_parallel" in sa and "audio_chunk_sec" in sa
              and "native_base64_max_mb" in su and "native_lazy_frames" in sb
              and "bili_download_parallel_parts" in schema["section_bili"]["fields"]
              and "max_tokens_1" not in sm and "upload_compress_over_mb" not in su)
        check("schema 新键默认值与代码一致",
              sf["scene_detect"]["default"] is True and sf["compress_before_frames"]["default"] is False
              and sa["audio_chunk_parallel"]["default"] is True and sa["audio_chunk_sec"]["default"] == 60
              and su["native_base64_max_mb"]["default"] == 20 and sb["native_lazy_frames"]["default"] is True
              and schema["section_bili"]["fields"]["bili_download_parallel_parts"]["default"] == 12)
        # native_base64_max_mb 要回填到模型组（llm_proxy 的内联上限），否则配置 >20 无效
        inst3, _ = sc.build_plugin(tmp + "/3", {})
        inst3._load_cfg({
            "section_basic": {"enabled": True, "video_analysis_enabled": True},
            "section_model_1": {"enabled_1": True, "model_name_1": "m", "api_base_1": "https://x/v1",
                                "api_key_1": "k", "mode_1": "native", "priority_1": 1,
                                "max_video_sec_1": 600},
            "section_upload": {"native_base64_max_mb": 30},
        })
        check("native_base64_max_mb 回填到模型组（llm_proxy 内联上限）",
              bool(inst3._profiles) and getattr(inst3._profiles[0], "max_inline_mb", 0) == 30
              and llm_proxy._inline_limit(inst3._profiles[0]) == 30,
              str(getattr(inst3._profiles[0], "max_inline_mb", None) if inst3._profiles else None))
        check("manifest 版本 = 1.20.0",
              json.loads(open(os.path.join(ROOT, "manifest.json"), encoding="utf-8").read())["version"] == "1.20.0")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


async def main():
    root = Path(tempfile.mkdtemp(prefix="v120_"))
    try:
        await frame_checks(root)
        await compress_checks(root)
        await bili_checks(root)
        await transcript_checks(root)
        await native_chain_checks(root)
        await upload_checks(root)
        await llm_checks(root)
        await cleanup_coverage_checks()
        await session_followup_checks(root)
        config_checks()
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("\n" + "=" * 60)
    print(f"通过 {len(PASS)} / 失败 {len(FAIL)}")
    if FAIL:
        print("失败项：")
        for f in FAIL:
            print("  ✗", f)
    print("=" * 60)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
