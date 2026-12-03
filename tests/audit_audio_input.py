"""离线审计模型组音频输入、模式隔离和转写回退。"""
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import selfcheck as sc


async def audit(root):
    inst, mm = sc.build_plugin(str(root))
    inst.audio_model = "asr"
    inst.audio_base_url = "https://example.invalid/v1"
    inst.bili_direct_url = False
    inst.upload_enabled = False
    src = root / "video.mp4"
    src.write_bytes(b"video")
    result = {
        "duration": 12, "total_frames": 1, "grid_count": 1, "scene_count": 0,
        "grids_base64": ["data:image/jpeg;base64,AA=="], "compressed_path": str(src),
    }
    schema = json.loads(sc.read("schema.json"))
    for group in range(1, 5):
        key = f"audio_input_{group}"
        section = f"section_model_{group}"
        cfg = {section: {f"enabled_{group}": True, key: True}}
        assert schema[section]["fields"][key]["default"] is False
        assert mm.ModelProfile.from_cfg(cfg, group).audio_input

    profile = mm.ModelProfile(1, True, "audio-model", None, "", "frames", 1, 60,
                              audio_input=True)
    inst._profiles = [profile]
    assert not inst._any_group_needs_stt()
    assert inst._start_transcript_task(str(src), skip_asr=True) is None
    assert not await inst._get_transcript(str(src), 1, skip_asr=True)

    async def extract(_source, dest, **_kwargs):
        Path(dest).write_bytes(b"wav")
        return dest

    async def slice_track(_source, dest, _start, _end):
        return await extract(_source, dest)

    async def encode(source, dest, _max_bytes):
        assert Path(source).stat().st_size > 0
        Path(dest).write_bytes(b"mp3")
        return None

    frames = AsyncMock(return_value="视觉分析")
    native = AsyncMock(side_effect=RuntimeError("视频格式不支持"))
    audio = AsyncMock(return_value="实际音频观察")
    sliced = AsyncMock(side_effect=slice_track)
    asr = AsyncMock(return_value={"segments": [{"start": 1, "end": 2, "text": "ASR文本"}]})
    subtitles = AsyncMock(return_value=([], "", 0))
    with patch.multiple(mm, analyze_frames=frames, analyze_native=native,
                        analyze_audio_native=audio, extract_audio=extract,
                        encode_audio_mp3=encode, slice_audio=sliced, asr_transcribe=asr,
                        detect_speech_ranges=AsyncMock(return_value=([(1, 2)], 12)),
                        get_bilibili_subtitle=subtitles):
        segs = [(1, 3), (5, 7)]
        _, label, _, _ = await inst._analyze_result(profile, result, segs, "问题", str(root))
        assert "frames" in label and native.await_count == 0
        assert [call.args[2:] for call in sliced.await_args_list] == segs
        assert audio.await_count == 2 and asr.await_count == 0
        assert "实际音频观察" in frames.await_args.args[-1]
        print("✓ frames 组逐段提交音频，随后走帧分析")

        profile.mode = "native"
        _, label, _, _ = await inst._analyze_result(profile, result, [], "问题", str(root))
        assert "native→frames" in label and native.await_count == 1
        assert "实际音频观察" in frames.await_args.args[-1]
        print("✓ native 视频失败仍单向降级，保留音频观察")

        profile.mode = "frames"
        profile.native_audio = True
        audio.side_effect = RuntimeError("音频格式不支持")
        # 已在查字幕时，回退请求必须在字幕缺失后继续跑 ASR。
        assert inst._start_transcript_task(str(src), bvid="BVempty", cid=1, skip_asr=True)
        await inst._analyze_result(profile, result, [], "问题", str(root),
                                   bili_bvid="BVempty", bili_cid=1)
        assert asr.await_count == 1 and subtitles.await_count == 1
        assert "ASR文本" in frames.await_args.args[-1]
        print("✓ 音频提交失败后复用进行中的字幕查询，并回退 ASR")

        bili = root / "bili.mp4"
        bili.write_bytes(b"another video")
        subtitles.return_value = ([{"start": 1, "end": 2, "text": "官方字幕"}], "zh", 1)
        tr = await inst._get_transcript(str(bili), 1, bvid="BVsub", cid=2, skip_asr=True)
        assert tr["asr_source"] == "bilibili_subtitle"
        await inst._analyze_result(profile, result, [], "问题", str(root), tr["doc"],
                                   bili_bvid="BVsub", bili_cid=2, audio_source=str(bili))
        assert "官方字幕" in frames.await_args.args[-1]
        assert asr.await_count == 1
        print("✓ 两个跳过 ASR 的开关同时启用时，B站官方字幕仍优先")

        inst.audio_base_url = ""
        _, _, note, _ = await inst._analyze_result(profile, result, [], "问题", str(root))
        assert "没有可用字幕或转写" in note
        print("✓ ASR 未配置时明确提示声音资料缺失")

    import llm_proxy

    mp3 = root / "audio.mp3"
    mp3.write_bytes(b"mp3")
    client = MagicMock()
    client.__aenter__.return_value = client
    client.chat.completions.create = AsyncMock(return_value=SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="音频观察"))]))
    with patch.object(llm_proxy, "AsyncOpenAI", return_value=client):
        await llm_proxy.analyze_audio_native(profile, str(mp3), "问题", "提示")
    request = client.chat.completions.create.await_args.kwargs
    assert request["messages"][0]["content"][0] == {
        "type": "input_audio", "input_audio": {"data": "bXAz", "format": "mp3"},
    }
    profile.name = "gemini-test"
    with patch.object(llm_proxy, "_generate_gemini", new_callable=AsyncMock) as generate:
        generate.return_value = "音频观察"
        await llm_proxy.analyze_audio_native(profile, str(mp3), "问题", "提示")
        generate.assert_awaited_once_with(profile, "bXAz", "audio/mp3", "问题", "提示")
    print("✓ frames 模型组可独立走 OpenAI 和 Gemini 两种音频请求")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="audit_audio_input_") as tmp:
        asyncio.run(audit(Path(tmp)))
