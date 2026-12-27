"""已发送消息台账：平台消息 ID → 来源（供用户引用 bot 已发消息时补说明）。

设计约束：
- 每个插件私有（`data/plugin_data/<plugin_id>/sent_ledger.json`），不跨插件共享；
- TTL 14 天、最多 1000 条（LRU 淘汰），内存/磁盘都有界；
- 发送成功后写入；查询 O(1)（按 `sid|mid`），另有同 adapter 前缀下的
  bvid / 文件名兜底；
- 写盘由调用方合并到后台线程（`asyncio.to_thread`），不阻塞发送/请求路径。
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

TTL_SEC = 14 * 24 * 3600
MAX_ENTRIES = 1000


class SentLedger:
    def __init__(self, data_dir, *, ttl: float = TTL_SEC, max_entries: int = MAX_ENTRIES,
                 logger=None) -> None:
        self.path = (Path(data_dir) / "sent_ledger.json") if data_dir else None
        self.ttl = float(ttl)
        self.max_entries = int(max_entries)
        self._log = logger
        self._entries: dict[str, dict] = {}
        self._dirty = False
        self._rev = 0
        self._load()

    # ── 存取 ────────────────────────────────────────────────

    @staticmethod
    def _key(sid: str, mid: str) -> str:
        return f"{sid}|{mid}"

    def _warn(self, msg: str) -> None:
        if self._log is not None:
            try:
                self._log.warning(msg)
            except Exception:
                pass

    def _load(self) -> None:
        if self.path is None:
            return
        try:
            if not self.path.is_file():
                return
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            entries = raw.get("entries") if isinstance(raw, dict) else None
            if isinstance(entries, dict):
                now = time.time()
                for key, value in entries.items():
                    if (
                        isinstance(value, dict)
                        and now - float(value.get("ts") or 0) <= self.ttl
                    ):
                        self._entries[str(key)] = value
            self._prune(now=time.time())
        except Exception as e:  # 损坏文件不阻塞插件加载
            self._warn(f"[sent_ledger] 台账读取失败（忽略）: {e}")

    def _prune(self, now: float | None = None) -> None:
        now = time.time() if now is None else now
        for key in [
            k for k, v in self._entries.items()
            if now - float(v.get("ts") or 0) > self.ttl
        ]:
            self._entries.pop(key, None)
        while len(self._entries) > self.max_entries:
            oldest = min(
                self._entries.items(), key=lambda kv: float(kv[1].get("ts") or 0)
            )[0]
            self._entries.pop(oldest, None)

    def record(self, sid, mid, *, kind: str = "", title: str = "", bvid: str = "",
               preset: str = "", name: str = "", trigger: str = "",
               source: str = "") -> None:
        """记录一条已发送消息；mid 缺失时退回按同会话文件名兜底。"""
        sid = str(sid or "")
        if not sid:
            return
        mid = str(mid or "")
        entry = {
            "sid": sid,
            "mid": mid,
            "kind": str(kind or ""),
            "title": str(title or ""),
            "bvid": str(bvid or ""),
            "preset": str(preset or ""),
            "name": str(name or ""),
            "trigger": str(trigger or ""),
            "source": str(source or ""),
            "ts": time.time(),
        }
        if mid:
            key = self._key(sid, mid)
        elif entry["name"]:
            key = f"{sid}|name:{entry['name']}"
        else:
            return
        self._entries.pop(key, None)  # 刷新 LRU 顺序
        self._entries[key] = entry
        self._prune()
        self._dirty = True
        self._rev += 1

    def _alive(self, entry: dict, now: float) -> bool:
        return now - float(entry.get("ts") or 0) <= self.ttl

    def lookup(self, sid, mid="", *, adapter_prefix: str = "", bvid: str = "",
               name: str = "") -> dict | None:
        """按消息 ID 查台账；查不到再按同 adapter 前缀下的 bvid / 文件名兜底。"""
        sid = str(sid or "")
        mid = str(mid or "")
        now = time.time()
        if mid:
            hit = self._entries.get(self._key(sid, mid))
            if hit is not None and self._alive(hit, now):
                return hit
            if adapter_prefix:
                prefix = adapter_prefix + ":"
                hits = [
                    v for v in self._entries.values()
                    if v.get("mid") == mid
                    and str(v.get("sid", "")).startswith(prefix)
                    and self._alive(v, now)
                ]
                if len(hits) == 1:
                    return hits[0]
        prefix = (adapter_prefix + ":") if adapter_prefix else ""
        if bvid:
            want = str(bvid).upper()
            hits = [
                v for v in self._entries.values()
                if str(v.get("sid", "")).startswith(prefix)
                and str(v.get("bvid", "")).upper() == want
                and self._alive(v, now)
            ]
            if hits:
                return max(hits, key=lambda v: float(v.get("ts") or 0))
        if name:
            want = str(name)
            hits = [
                v for v in self._entries.values()
                if str(v.get("sid", "")).startswith(prefix)
                and str(v.get("name", "")) == want
                and self._alive(v, now)
            ]
            if hits:
                return max(hits, key=lambda v: float(v.get("ts") or 0))
        return None

    # ── 持久化 ──────────────────────────────────────────────

    @property
    def dirty(self) -> bool:
        return self._dirty

    def save_sync(self) -> None:
        """原子写盘（tmp + os.replace）。

        快照 entries + 每次用独立 tmp（pid+线程号）：即使事件循环在写盘期间新增记录、
        或 terminate 与后台写盘并发，也不会迭代中的 dict 被改 / 互相覆盖临时文件。
        """
        if self.path is None or not self._dirty:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            rev = self._rev
            tmp = f"{self.path}.tmp.{os.getpid()}.{threading.get_ident()}"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(
                    {"version": 1, "entries": dict(self._entries)},
                    f, ensure_ascii=False,
                )
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
            if self._rev == rev:
                self._dirty = False
        except Exception as e:
            self._warn(f"[sent_ledger] 台账写入失败（忽略）: {e}")
