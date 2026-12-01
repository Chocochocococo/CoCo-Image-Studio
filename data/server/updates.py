# -*- coding: utf-8 -*-
"""有新版時通知：向 GitHub 查公開版最新的 Release，比這份 CoCo 新，介面右上角就提示（下載、取代檔案還是使用者自己來）。

- ⚙ 設定 →「其他」可以關（UPDATE_CHECK，預設開）；關掉時完全不連線
- 一次開著只查一次（同一次開超過一天才再查；連不上的一小時後再試），結果放記憶體，不寫檔
- 送的是一般的 GET（GitHub 的公開 API，不用登入），不帶使用者的任何資料
- 連不上、被擋、回應怪：當作沒有新版，不提示也不記錯誤（離線是常態）
- 給介面的網址自己組，不用回應裡的；版本號只收 v0.1.2 這種格式（介面用 textContent 顯示）
"""

import http.client
import json
import re
import threading
import time
import urllib.request

from .state import APP_VERSION, SET

REPO = "Chocochocococo/CoCo-Image-Studio"      # 跟 web/js/about.js 的 LINKS.github 一樣（tests/test_updates.py 檢查）
API = f"https://api.github.com/repos/{REPO}/releases/latest"
TIMEOUT = 5
TTL_OK = 24 * 3600          # 查到了：一天內不再查
TTL_FAIL = 3600             # 連不上：一小時後再試（開 CoCo 時剛好沒網路，之後連上了還查得到）
VERSION = re.compile(r"v?(\d+(?:\.\d+){0,3})")

_lock = threading.Lock()
_cache = {}                 # {"at": 查的時間, "tag": "v0.1.2" 或 None（查不到）}


def parse(v):
    """'v0.1.2'、'0.1.2' → (0, 1, 2)；其他格式 None"""
    m = VERSION.fullmatch(str(v or "").strip())
    return tuple(int(x) for x in m.group(1).split(".")) if m else None


def newer(latest, current):
    """latest 比 current 新（0.1 跟 0.1.0 一樣）；任一個看不懂就當作不是"""
    a, b = parse(latest), parse(current)
    if a is None or b is None:
        return False
    n = max(len(a), len(b))
    return a + (0,) * (n - len(a)) > b + (0,) * (n - len(b))


def _fetch():
    """GitHub 上最新的 Release 的標籤（'v0.1.2'）；格式不對 None。連不上會丟 OSError"""
    req = urllib.request.Request(API, headers={"Accept": "application/vnd.github+json",
                                               "User-Agent": f"CoCo-Image-Studio/{APP_VERSION or 'dev'}"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        data = json.loads(r.read(1 << 20))
    tag = data.get("tag_name") if isinstance(data, dict) else None
    return tag.strip() if isinstance(tag, str) and parse(tag) else None


def status(now=time.time):
    """{"enabled", "current", "latest": 比較新的版本號（'0.1.2'，沒有就空字串）, "url": 那一版的 Release 頁}"""
    if not SET.load().get("UPDATE_CHECK", True):
        return {"enabled": False, "current": APP_VERSION, "latest": "", "url": ""}
    with _lock:
        if not _cache or now() - _cache["at"] > (TTL_OK if _cache["tag"] else TTL_FAIL):
            try:
                tag = _fetch()
            except (OSError, ValueError, http.client.HTTPException):
                tag = None
            _cache.update(at=now(), tag=tag)
        tag = _cache["tag"]
    if not (tag and newer(tag, APP_VERSION)):
        return {"enabled": True, "current": APP_VERSION, "latest": "", "url": ""}
    return {"enabled": True, "current": APP_VERSION, "latest": tag.lstrip("v"), "url": f"https://github.com/{REPO}/releases/tag/{tag}"}
