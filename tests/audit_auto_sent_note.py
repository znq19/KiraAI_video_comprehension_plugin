"""自动发送标注 + 引用说明 + 防重发回归测试（离线，不依赖 KiraAI 本体）。

覆盖：
  A. im_message hook 不阻塞（短链解析在后台）
  B. 标注记录在「检测到链接时」就写好 → 当轮 LLM 一定能看到
  C. pending 用“已由插件接管，将…”（不宣称已发送）；pending 注入后保留记录；终态 sent/failed 写对应文案
  D. 原消息不在 batch：不追加提示，但保留记录（跨轮只按 message_id 精确匹配，P12 B）
  E. 防重发窗口：pending 拦、sent 180s 内拦、failed 放行
  F. 引用说明：发送时记台账 → 用户引用时在当轮消息末尾补说明（不唤醒新回合）、幂等、kind 校验、TTL、持久化
  G. 修复：不再有恒真的“video_auto_sent prompt”断言

跑法：cd <插件目录> && python3 tests/audit_auto_sent_note.py
"""
import asyncio
import os
import sys
import tempfile
import time
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import selfcheck as sc

PASS, FAIL = [], []


def check(name, cond, extra=""):
    (PASS if cond else FAIL).append(name)
    print(f"{'✓' if cond else '✗'} {name}" + (f"  [{extra}]" if extra and not cond else ""))


def Text():
    return sys.modules["core.chat.message_elements"].Text


def make_event(mod, text, mid="m1", sid="qq:gm:g1"):
    return types.SimpleNamespace(
        session=types.SimpleNamespace(sid=sid),
        adapter=types.SimpleNamespace(name="QQ", platform="QQ"),
        message=types.SimpleNamespace(message_id=mid, self_id="10000", raw_message=None,
                                      chain=[Text()(text)]),
        raw_message=None)


def make_batch(mod, msgs, sid="qq:gm:g1"):
    return types.SimpleNamespace(session=types.SimpleNamespace(sid=sid), messages=msgs)


def make_req(mod, *texts):
    Prompt = sys.modules["core.prompt_manager"].Prompt
    return types.SimpleNamespace(
        user_prompt=[Prompt(t, name="message", source="system", render_template=False)
                     for t in texts])


def recs(inst, sid="qq:gm:g1"):
    v = inst._auto_sent.get(sid) or []
    return [v] if isinstance(v, dict) else v


class Reply:
    def __init__(self, mid="", chain=None, message_content=None):
        self.message_id = str(mid)
        self.chain = chain
        self.message_content = message_content


class Record:
    def __init__(self, record=None, name=None, mime=None):
        self.record = record
        self.name = name


class Video:
    def __init__(self, file="", name=None, size=None, mime=None):
        self.file = file
        self.name = name


async def t_hook_nonblocking():
    tmp = tempfile.mkdtemp(prefix="vc_note_")
    inst, mod = sc.build_plugin(tmp)
    inst.auto_send_link = True
    inst.bili_enabled = True
    inst.auto_send_allowed_sid = []
    inst.auto_send_dry_run = False
    inst.dl_timeout = 5
    inst.send_dedup_enabled = True          # 默认关闭；这里显式开启以验证窗口逻辑
    inst.send_dedup_window_sec = 20
    calls = []

    async def slow_send(_ev, bvid, quality="", sid="", adapter_name="", info=None, **kw):
        calls.append(bvid)
        await asyncio.sleep(3)
        return "✅ 已发送：T\nBV: BV1xx411c7mD | ⏱ 1:00 | 质量: medium\n📁 本地路径: /tmp/v.mp4"

    async def slow_extract(url, *a, **k):
        await asyncio.sleep(5)
        return "BV1xx411c7mD"

    async def fake_info(bvid, *a, **k):
        return {"title": "T", "duration": 60}

    inst._send_video_by_bvid = slow_send
    mod.extract_bvid = slow_extract
    mod.get_bili_info = fake_info
    ev = make_event(mod, "看看 https://b23.tv/V5Xhy88")
    t0 = time.time()
    await inst._auto_send_hook(ev)
    cost = time.time() - t0
    check("A1 hook 不阻塞（<200ms，短链解析在后台）", cost < 0.2, f"{cost*1000:.0f}ms")
    rec = recs(inst)[0] if recs(inst) else {}
    check("B1 检测时即写入 pending 记录", rec.get("state") == "pending", str(rec))
    check("B2 匹配键含短链 id", "V5Xhy88" in (rec.get("match_keys") or []), str(rec))
    check("D1 pending 期间查重命中", inst._recent_auto_hit("qq:gm:g1", "", "https://b23.tv/V5Xhy88") is not None)

    # 当轮 LLM 请求（1.5s 之后，下载还没完）
    await asyncio.sleep(1.5)
    other = types.SimpleNamespace(chain=[Text()("别的话")])
    link = types.SimpleNamespace(message_id="m1", chain=[Text()("看看 https://b23.tv/V5Xhy88")])
    req = make_req(mod, "别的话", "看看 https://b23.tv/V5Xhy88")
    await inst._inject_auto_sent_note(make_batch(mod, [other, link]), req)
    check("B3 标注落在原始链接消息上", "系统提示" in req.user_prompt[1].content, req.user_prompt[1].content)
    check("B4 未污染其他消息", "系统提示" not in req.user_prompt[0].content)
    check("B5 pending 文案是“将…”且不宣称已发送",
          "已由插件接管，将自动下载并发送" in req.user_prompt[1].content
          and "已由插件自动下载并发送" not in req.user_prompt[1].content,
          req.user_prompt[1].content)
    check("B6 pending 注入后记录保留（P1 A + P12 B）", bool(inst._auto_sent.get("qq:gm:g1")))

    # 同文本但不同 message_id 的新消息（重发）不应被旧记录误标（跨轮只按 message_id）
    repost = types.SimpleNamespace(message_id="m-repost",
                                   chain=[Text()("看看 https://b23.tv/V5Xhy88")])
    req_rep = make_req(mod, "看看 https://b23.tv/V5Xhy88")
    await inst._inject_auto_sent_note(make_batch(mod, [repost]), req_rep)
    check("B6b 重发同文本不误标（跨轮只按 message_id）",
          "系统提示" not in req_rep.user_prompt[0].content,
          req_rep.user_prompt[0].content)

    for t in list(inst._background_tasks):
        if not t.done():
            await t
    rec = recs(inst)[0] if recs(inst) else {}
    check("B7 发送完成 → state=sent", rec.get("state") == "sent", str(rec))
    _recs = inst._recent_auto.get("qq:gm:g1") or {}
    _hit = _recs.get("BV1XX411C7MD") or ()
    check("B7b 发送完成 → 窗口状态=sent", len(_hit) >= 3 and _hit[2] == "sent", str(_recs))

    # 终态 sent 再命中（同 message_id）→ 写“已…”并消费
    rec["state"] = "sent"
    req2 = make_req(mod, "看看 https://b23.tv/V5Xhy88")
    await inst._inject_auto_sent_note(make_batch(mod, [link]), req2)
    check("B8 sent 文案正确", "已由插件自动下载并发送" in req2.user_prompt[0].content,
          req2.user_prompt[0].content)
    check("B9 终态注入后记录已消费", "qq:gm:g1" not in inst._auto_sent)

    # 成功后再来一轮（新消息）：静默
    req3 = make_req(mod, "新消息")
    new_msg = types.SimpleNamespace(chain=[Text()("新消息")])
    await inst._inject_auto_sent_note(make_batch(mod, [new_msg]), req3)
    check("B10 成功不重复刷标注", "系统提示" not in req3.user_prompt[0].content)
    check("D2 sent 窗口内查重命中", inst._recent_auto_hit("qq:gm:g1", "BV1xx411c7mD") is not None)
    _k = "BV1XX411C7MD"
    _recs = inst._recent_auto.get("qq:gm:g1") or {}
    if _k in _recs:
        _recs[_k] = (_recs[_k][0] - 21, _recs[_k][1], _recs[_k][2])
    check("D2b 超过 20s 窗口不再拦", inst._recent_auto_hit("qq:gm:g1", "BV1xx411c7mD") is None)
    check("D3 发送次数=1", len(calls) == 1, str(calls))
    inst.send_dedup_enabled = False
    check("D4 默认关闭时完全不拦", inst._recent_auto_hit("qq:gm:g1", "BV1xx411c7mD") is None)
    sc.shutil.rmtree(tmp, ignore_errors=True)


async def t_card_message():
    """QQ 小程序卡片（非 Text 元素）也要能定位到那条消息并标注。"""
    tmp = tempfile.mkdtemp(prefix="vc_note_")
    inst, mod = sc.build_plugin(tmp)
    inst.auto_send_link = True
    inst.bili_enabled = True
    inst.auto_send_allowed_sid = []
    inst.auto_send_dry_run = False
    inst.dl_timeout = 5

    class Card:
        def __init__(self, url):
            self.data = {"app": "com.tencent.miniapp_01",
                         "meta": {"detail_1": {"qqdocurl": url, "title": "卡片"}}}

        def __repr__(self):
            return "Card"

    msg = types.SimpleNamespace(message_id="m-card", self_id="10000", raw_message=None,
                                chain=[Card("https://b23.tv/V5Xhy88")])
    ev = types.SimpleNamespace(session=types.SimpleNamespace(sid="qq:gm:g1"),
                               adapter=types.SimpleNamespace(name="QQ", platform="QQ"),
                               message=msg, raw_message=None)
    ok = False

    async def fake_send(*a, **k):
        return "✅ 已发送：T\n📁 本地路径: /tmp/v.mp4"

    async def fake_extract(url, *a, **k):
        return "BV1xx411c7mD"

    async def fake_info(bvid, *a, **k):
        return {"title": "T", "duration": 60}

    inst._send_video_by_bvid = fake_send
    mod.extract_bvid = fake_extract
    mod.get_bili_info = fake_info
    await inst._auto_send_hook(ev)
    ok = "qq:gm:g1" in inst._auto_sent
    req = make_req(mod, "<card>")
    batch_msg = types.SimpleNamespace(chain=[Card("https://b23.tv/V5Xhy88")])
    await inst._inject_auto_sent_note(make_batch(mod, [batch_msg]), req)
    for t in list(inst._background_tasks):
        if not t.done():
            await t
    check("E1 卡片消息能检测到链接", ok)
    check("E2 卡片消息也能标注", "系统提示" in req.user_prompt[0].content,
          req.user_prompt[0].content)
    sc.shutil.rmtree(tmp, ignore_errors=True)


async def t_fail_and_p12b():
    tmp = tempfile.mkdtemp(prefix="vc_note_")
    inst, mod = sc.build_plugin(tmp)
    inst.auto_send_link = True
    inst.bili_enabled = True
    inst.auto_send_allowed_sid = []
    inst.auto_send_dry_run = False
    inst.dl_timeout = 5
    inst.send_dedup_enabled = True
    inst.send_dedup_window_sec = 20

    async def fail_send(*a, **k):
        return "⚠️ 下载失败：网络错误"

    async def fake_info(bvid, *a, **k):
        return {"title": "T", "duration": 60}

    mod.get_bili_info = fake_info
    inst._send_video_by_bvid = fail_send
    ev = make_event(mod, "https://b23.tv/V5Xhy88")
    await inst._auto_send_hook(ev)
    req = make_req(mod, "看看 https://b23.tv/V5Xhy88")
    msg = types.SimpleNamespace(message_id="m1",
                                chain=[Text()("看看 https://b23.tv/V5Xhy88")])
    await inst._inject_auto_sent_note(make_batch(mod, [msg]), req)
    check("F1 pending 先标注（不宣称已发送）", "将自动下载并发送" in req.user_prompt[0].content)
    check("F2 pending 注入后记录保留", "qq:gm:g1" in inst._auto_sent)
    for t in list(inst._background_tasks):
        if not t.done():
            await t
    check("D5 失败放行重试", inst._recent_auto_hit("qq:gm:g1", "", "https://b23.tv/V5Xhy88") is None)

    # 失败发生在首次注入之前：首次注入直接写失败原因
    inst._auto_sent["qq:gm:g1"] = [{
        "rid": "r", "state": "failed", "bvid": "BV1xx411c7mD", "title": "",
        "file_path": "", "match_keys": ["BV1xx411c7mD", "V5Xhy88"],
        "message_id": "m1", "reason": "网络错误", "ts": time.time(),
    }]
    req2 = make_req(mod, "看看 https://b23.tv/V5Xhy88")
    await inst._inject_auto_sent_note(make_batch(mod, [msg]), req2)
    check("F3 失败在首轮就能说明", "自动发送失败" in req2.user_prompt[0].content,
          req2.user_prompt[0].content)
    check("F4 失败终态注入后消费", "qq:gm:g1" not in inst._auto_sent)

    # P12 B：原消息不在 batch → 不追加提示，但保留记录；跨轮只按 message_id 匹配
    inst._auto_sent["qq:gm:g1"] = [{
        "rid": "r", "state": "sent", "bvid": "BV1xx411c7mD", "title": "T",
        "file_path": "/tmp/v.mp4", "match_keys": ["BV1xx411c7mD"], "message_id": "zzz",
        "ts": time.time(),
    }]
    req3 = make_req(mod, "另一个人说话")
    other = types.SimpleNamespace(message_id="m-other", chain=[Text()("另一个人说话")])
    await inst._inject_auto_sent_note(make_batch(mod, [other]), req3)
    check("C1 原消息不在 batch → 不追加任何提示", req3.user_prompt[0].content == "另一个人说话",
          req3.user_prompt[0].content)
    check("C2 记录保留到 TTL（P12 B）", bool(inst._auto_sent.get("qq:gm:g1")))
    check("C2b 已标记 attempted", recs(inst)[0].get("attempted") is True)
    # 同文本新消息（不同 mid）不误标
    req4 = make_req(mod, "另一个人说话")
    await inst._inject_auto_sent_note(
        make_batch(mod, [types.SimpleNamespace(message_id="m-new", chain=[Text()("另一个人说话")])]), req4)
    check("C3 跨轮不按文本误标", req4.user_prompt[0].content == "另一个人说话",
          req4.user_prompt[0].content)
    # 同 message_id 命中 → 标注并消费
    req5 = make_req(mod, "随便")
    await inst._inject_auto_sent_note(
        make_batch(mod, [types.SimpleNamespace(message_id="zzz", chain=[Text()("随便")])]), req5)
    check("C4 跨轮按 message_id 命中", "已由插件自动下载并发送" in req5.user_prompt[0].content,
          req5.user_prompt[0].content)
    check("C5 命中后消费", "qq:gm:g1" not in inst._auto_sent)
    sc.shutil.rmtree(tmp, ignore_errors=True)


async def t_title_prefetch():
    """后台预取 get_bili_info → 1.5s 的标注尽量带《标题》。"""
    tmp = tempfile.mkdtemp(prefix="vc_note_")
    inst, mod = sc.build_plugin(tmp)
    inst.auto_send_link = True
    inst.bili_enabled = True
    inst.auto_send_allowed_sid = []
    inst.auto_send_dry_run = False
    inst.dl_timeout = 5

    async def fake_info(bvid, *a, **k):
        return {"title": "预取标题", "duration": 60}

    async def fake_extract(url, *a, **k):
        return "BV1xx411c7mD"

    async def slow_send(*a, **k):
        await asyncio.sleep(0.3)
        return "✅ 已发送：预取标题\nBV: BV1xx411c7mD | ⏱ 1:00 | 质量: low\n📁 本地路径: /tmp/v.mp4"

    mod.get_bili_info = fake_info
    mod.extract_bvid = fake_extract
    inst._send_video_by_bvid = slow_send
    ev = make_event(mod, "https://b23.tv/V5Xhy88")
    await inst._auto_send_hook(ev)
    for _ in range(20):
        rec = recs(inst)[0] if recs(inst) else {}
        if rec.get("title"):
            break
        await asyncio.sleep(0.02)
    rec = recs(inst)[0] if recs(inst) else {}
    check("L1 后台预取到标题", rec.get("title") == "预取标题", str(rec.get("title")))
    msg = types.SimpleNamespace(message_id="m1",
                                chain=[Text()("https://b23.tv/V5Xhy88")])
    req = make_req(mod, "https://b23.tv/V5Xhy88")
    await inst._inject_auto_sent_note(make_batch(mod, [msg]), req)
    check("L2 当轮标注带《标题》", "《预取标题》" in req.user_prompt[0].content,
          req.user_prompt[0].content)
    for t in list(inst._background_tasks):
        if not t.done():
            await t
    sc.shutil.rmtree(tmp, ignore_errors=True)


async def t_quote_note():
    """引用说明：发送时记台账 → 用户引用时在当轮消息末尾补说明（不唤醒新回合）。"""
    tmp = tempfile.mkdtemp(prefix="vc_quote_")
    inst, mod = sc.build_plugin(tmp)
    inst._ledger = mod.SentLedger(os.path.join(tmp, "plugin_data"), logger=None)
    inst._record_video_sent(
        "qq:gm:g1", "8888", title="标题", bvid="BV1xx411c7mD",
        name="BV1xx411c7mD.mp4", trigger="link", source="https://b23.tv/V5Xhy88")
    check("Q1 台账记录 message_id", inst._ledger.lookup("qq:gm:g1", "8888") is not None)

    chain = [Reply("8888", chain=[Video("x.mp4", name="BV1xx411c7mD.mp4")]), Text()(" 这个视频讲的啥")]
    msg = types.SimpleNamespace(message_id="mq", message_str="", chain=chain)
    batch = make_batch(mod, [msg])
    req = make_req(mod, "[Reply ID: 8888 content: [Video name: BV1xx411c7mD.mp4]] 这个视频讲的啥")
    before_bg = len([t for t in inst._background_tasks if not t.done()])
    await inst._inject_quoted_note(batch, req)
    content = req.user_prompt[0].content
    check("Q2 引用说明追加在消息末尾",
          content.endswith("[系统提示：被引用的视频《标题》（BV1xx411c7mD）是插件此前根据 B站链接自动下载并发送的]"),
          content)
    check("Q3 不额外发送/不唤醒", len([t for t in inst._background_tasks if not t.done()]) == before_bg)
    check("Q4 说明不带 URL", "http" not in content)
    await inst._inject_quoted_note(batch, req)
    check("Q5 幂等不重复", req.user_prompt[0].content.count("被引用的视频") == 1)

    # kind 不符：引用的是语音，台账是视频 → 不注入
    req2 = make_req(mod, "[Reply ID: 8888 content: [Record ...]] 这是啥")
    batch2 = make_batch(mod, [types.SimpleNamespace(
        message_id="mq2", message_str="", chain=[Reply("8888", chain=[Record("x")])])])
    await inst._inject_quoted_note(batch2, req2)
    check("Q6 kind 不符不注入", "被引用的视频" not in req2.user_prompt[0].content)

    # 未知 mid 不注入
    req3 = make_req(mod, "[Reply ID: 9999 content: [Video ...]] 这是啥")
    batch3 = make_batch(mod, [types.SimpleNamespace(
        message_id="mq3", message_str="", chain=[Reply("9999", chain=[Video("x.mp4")])])])
    await inst._inject_quoted_note(batch3, req3)
    check("Q7 未知消息不注入", req3.user_prompt[0].content == "[Reply ID: 9999 content: [Video ...]] 这是啥")

    # 平台没返回 message_id → 按文件名兜底记录，引用内容带文件名时可命中
    inst._record_video_sent("qq:gm:g1", None, title="本地视频", bvid="",
                            name="local_clip.mp4", trigger="tool", source="local")
    req4 = make_req(mod, "[Reply ID:  content: [Video name: local_clip.mp4]] 这是啥")
    batch4 = make_batch(mod, [types.SimpleNamespace(
        message_id="mq4", message_str="",
        chain=[Reply("", chain=[Video("local_clip.mp4", name="local_clip.mp4")])])])
    await inst._inject_quoted_note(batch4, req4)
    check("Q10 无 message_id 时按文件名兜底命中",
          "被引用的视频《本地视频》是插件此前自动发送的本地视频" in req4.user_prompt[0].content,
          req4.user_prompt[0].content)

    # 持久化 + TTL
    await asyncio.to_thread(inst._ledger.save_sync)
    led2 = mod.SentLedger(os.path.join(tmp, "plugin_data"), logger=None)
    check("Q8 台账持久化可重载", led2.lookup("qq:gm:g1", "8888") is not None)
    inst._ledger._entries["qq:gm:g1|8888"]["ts"] = time.time() - 15 * 24 * 3600
    check("Q9 超过 14 天不命中", inst._ledger.lookup("qq:gm:g1", "8888") is None)
    sc.shutil.rmtree(tmp, ignore_errors=True)




async def t_notice_ignored():
    """插件自己的 publish_notice（is_notice=True）不能触发自动发送/检测（防自循环）。"""
    tmp = tempfile.mkdtemp(prefix="vc_notice_ign_")
    inst, mod = sc.build_plugin(tmp)
    inst.auto_send_link = True
    inst.bili_enabled = True
    inst.auto_send_allowed_sid = []
    inst.auto_send_dry_run = False
    inst.dl_timeout = 5
    ev = make_event(mod, "请看 https://b23.tv/V5Xhy88")
    ev.message.is_notice = True
    await inst._auto_send_hook(ev)
    await inst._detect(ev)
    check("N1 is_notice 不触发自动发送", not inst._auto_sent)
    check("N2 is_notice 不创建后台任务",
          not [t for t in inst._background_tasks if not t.done()])
    sc.shutil.rmtree(tmp, ignore_errors=True)


async def main():
    await t_hook_nonblocking()
    await t_card_message()
    await t_fail_and_p12b()
    await t_title_prefetch()
    await t_quote_note()
    await t_notice_ignored()
    print("\n" + "=" * 60)
    print(f"通过 {len(PASS)} / 失败 {len(FAIL)}")
    if FAIL:
        print("失败项：" + ", ".join(FAIL))
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
