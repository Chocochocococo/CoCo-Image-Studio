# -*- coding: utf-8 -*-
"""到 Civitai 查詢沒有資料的模型與 LoRA（docs/ASSETS_PLAN.md 的 F2）。

使用者 2026-11-28 決定：按了才查；用使用者自己的 Civitai API 金鑰。預覽圖原本不下載，使用者 2026-11-29 改成：
查到時自動下載一張當封面（分級最低的那張，影片不算；縮到最長邊 1024 存在 covers/，不寫進模型資料夾；自己換的封面優先）。
- 只送檔案的 SHA256 與金鑰（Authorization: Bearer）。Civitai 的使用條款 §11.4（2026-11-26 版，2026-11-28 讀過）：
  用程式存取要透過他們提供的介面（例如公開的 API），「用自己的有效憑證、在速率限制內」，所以沒有金鑰就不查。
- API（developer.civitai.com/site/reference 的 model-versions.md、models.md，2026-11-28 讀過）：
  GET /api/v1/model-versions/by-hash/{hash}（不分大小寫，找不到回 404）；標籤、作者、說明在 GET /api/v1/models/{modelId}。
  沒有公布速率限制，429 時照 Retry-After 等（沒有就 1、2、4… 秒，最多 30 秒）。
- 查到的存在 civitai_info.json：照 SHA256 記，另外記「種類:檔名主體」→ SHA256 與檔案大小（搬了資料夾、雜湊值還沒重算時也找得到；
  大小不同＝換成別的檔了，不算）。
  不寫進模型資料夾。金鑰存在 civitai_key.json；兩個都不進 git，金鑰不會再送回網頁。
"""

import json
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from . import lorahash
from .resources import res_scan
from .state import APP_VERSION, C

from i18n import tr

API = "https://civitai.com/api/v1"
KINDS = ("model", "lora", "vae", "embedding")       # Civitai 上有的種類（文字編碼器不算）
TIMEOUT = 20
MAX_BYTES = 8 << 20                                  # 一個回應最多讀這麼多（/models/{id} 含所有版本，通常幾百 KB）
GAP = 0.5                                            # 一次查好幾個時，每個檔案之間至少隔幾秒
RETRIES = 3                                          # 429（太多請求）最多等幾次
BACKOFF_MAX = 30
TRAINED_MAX = 40
IMAGE_BYTES = 30 << 20                               # 預覽圖最多讀這麼多（原圖常是好幾 MB 的 PNG）
VIDEO_EXT = (".mp4", ".webm", ".mov", ".gif")
# 只寫發布的版本號（data/VERSION），不寫 git 的 commit 碼
USER_AGENT = "CoCo-Image-Studio" + (f"/{APP_VERSION}" if APP_VERSION else "")
KEY_RE = re.compile(r"[A-Za-z0-9_\-]{16,200}")
_LOCK = threading.Lock()
_JOB_LOCK = threading.Lock()
JOB = {"running": False, "kind": "", "total": 0, "done": 0, "found": 0, "missing": 0, "failed": 0, "current": "",
       "error": "", "finished": 0, "stop": False}


class CivitaiError(Exception):
    """給使用者看的錯誤（已經照介面語言翻好）。fatal：一次查好幾個時要停下來（沒有金鑰、金鑰不對、連不上、一直太多請求）"""

    def __init__(self, msg, fatal=False):
        super().__init__(msg)
        self.fatal = fatal


class _Busy(Exception):
    def __init__(self, wait):
        super().__init__(wait)
        self.wait = wait


def _root():
    return Path(getattr(C, "ROOT", Path(C.DB_PATH).parent))


def key_file():
    return _root() / "civitai_key.json"


def cache_file():
    return _root() / "civitai_info.json"


def _write(f, d):
    tmp = f.with_name(f.name + ".tmp")
    try:
        tmp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        tmp.replace(f)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------- 金鑰
def get_key():
    try:
        d = json.loads(key_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    k = str(d.get("key") or "") if isinstance(d, dict) else ""
    return k if KEY_RE.fullmatch(k) else ""


def has_key():
    return bool(get_key())


def set_key(key):
    """存使用者貼上的金鑰（空的＝移除），回傳現在有沒有金鑰。格式不對丟 ValueError（不帶金鑰本身，免得寫進紀錄）"""
    k = "".join(str(key or "").split())
    if not k:
        key_file().unlink(missing_ok=True)
        return False
    if not KEY_RE.fullmatch(k):
        raise ValueError("bad key format")
    _write(key_file(), {"key": k})
    return True


# ---------------------------------------------------------------- 查過的結果
def _load():
    try:
        d = json.loads(cache_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        d = None
    if not isinstance(d, dict) or not isinstance(d.get("sha"), dict) or not isinstance(d.get("keys"), dict):
        return {"sha": {}, "keys": {}}
    return d


def _size(path):
    try:
        return Path(path).stat().st_size
    except OSError:
        return None


def _remember(note_key, sha, entry, size):
    with _LOCK:
        d = _load()
        d["sha"][sha] = entry
        d["keys"][note_key] = {"sha": sha, "size": size}
        _write(cache_file(), d)


def tables():
    """資源庫的清單一次讀進來用：查過的結果與算過的雜湊值（不要每個資源讀一次檔）"""
    return _load(), lorahash.table()


def cached(note_key, path, tabs=None):
    """查過的結果 {at, found, info}；沒查過回 None。雜湊值知道的話照雜湊值找（檔案換過內容就不算），
    不知道才照檔名找，而且大小要一樣（同名的檔換成新版、還沒重算雜湊值時，不拿舊版的資料）"""
    d, hashes = tabs or tables()
    sha = lorahash.known(path, hashes)
    k = d["keys"].get(note_key)
    if not sha and isinstance(k, dict) and k.get("size") is not None and k.get("size") == _size(path):
        sha = str(k.get("sha") or "")
    e = d["sha"].get(sha) if sha else None
    return e if isinstance(e, dict) else None


# ---------------------------------------------------------------- 連線
def _retry_after(e):
    try:
        return max(0.0, float(e.headers.get("Retry-After")))
    except (TypeError, ValueError, AttributeError):
        return None


def _get(path, key, opener=None):
    """GET 一個 API；404 回 None。錯誤換成給使用者看的 CivitaiError（429 丟 _Busy）"""
    req = urllib.request.Request(API + path, headers={
        "Authorization": f"Bearer {key}", "Accept": "application/json", "User-Agent": USER_AGENT})
    open_ = opener or (lambda r: urllib.request.urlopen(r, timeout=TIMEOUT))
    try:
        with open_(req) as r:
            body = r.read(MAX_BYTES + 1)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        if e.code in (401, 403):
            raise CivitaiError(tr("srv.civitai.badKey", code=e.code), fatal=True) from None
        if e.code == 429:
            raise _Busy(_retry_after(e)) from None
        raise CivitaiError(tr("srv.civitai.http", code=e.code)) from None
    except (urllib.error.URLError, OSError):
        raise CivitaiError(tr("srv.civitai.offline"), fatal=True) from None
    if len(body) > MAX_BYTES:
        raise CivitaiError(tr("srv.civitai.bad"))
    try:
        return json.loads(body.decode("utf-8"))
    except ValueError:
        raise CivitaiError(tr("srv.civitai.bad")) from None


def _call(path, key, opener=None, sleep=time.sleep):
    """_get 加上 429 的等待：照 Retry-After，沒有就 1、2、4 秒（最多 BACKOFF_MAX），等 RETRIES 次還是太多就放棄"""
    for i in range(RETRIES + 1):
        try:
            return _get(path, key, opener)
        except _Busy as b:
            if i == RETRIES:
                break
            sleep(min(BACKOFF_MAX, b.wait if b.wait is not None else 2 ** i))
    raise CivitaiError(tr("srv.civitai.busy"), fatal=True)


def _num(x):
    return x if isinstance(x, int) and not isinstance(x, bool) and x > 0 else 0


def shape(ver, model):
    """Civitai 的版本與模型 → 跟 assets.civitai_info（StabilityMatrix 的 .cm-info.json）一樣的格式，加上 trained（觸發詞）與 src"""
    from .assets import CIVITAI_TAGS_MAX, _html_text
    ver = ver if isinstance(ver, dict) else {}
    model = model if isinstance(model, dict) else {}
    vm = ver.get("model") if isinstance(ver.get("model"), dict) else {}
    creator = model.get("creator") if isinstance(model.get("creator"), dict) else {}

    def s(x):
        return " ".join(str(x or "").split()) if isinstance(x, (str, int, float)) and not isinstance(x, bool) else ""

    def uniq(xs, n):
        out = []
        for x in xs:
            v = s(x.get("name") if isinstance(x, dict) else x)
            if v and v.lower() not in (y.lower() for y in out):
                out.append(v)
        return out[:n]

    mid, vid = _num(ver.get("modelId")), _num(ver.get("id"))
    url = f"https://civitai.com/models/{mid}" + (f"?modelVersionId={vid}" if vid else "") if mid else ""
    tags = model.get("tags") if isinstance(model.get("tags"), list) else []
    trained = ver.get("trainedWords") if isinstance(ver.get("trainedWords"), list) else []
    # 說明是 HTML，原樣交給 _html_text（段落與換行要留著）；模型的沒有才用版本的
    desc = next((x for x in (model.get("description"), ver.get("description")) if isinstance(x, str) and x.strip()), "")
    return {"name": s(model.get("name") or vm.get("name")), "version": s(ver.get("name")), "base": s(ver.get("baseModel")),
            "author": s(creator.get("username")), "tags": uniq(tags, CIVITAI_TAGS_MAX), "nsfw": bool(model.get("nsfw") or vm.get("nsfw")),
            "url": url, "desc": _html_text(desc), "trained": uniq(trained, TRAINED_MAX), "src": "api"}


def pick_image(ver):
    """版本的預覽圖挑一張當封面：分級（nsfwLevel，越小越一般）最低的，同級取前面的；影片不算；網址要是 https 的 civitai.com"""
    imgs = ver.get("images") if isinstance(ver, dict) and isinstance(ver.get("images"), list) else []
    best = None
    for i, x in enumerate(imgs):
        if not isinstance(x, dict) or not isinstance(x.get("url"), str) or x.get("type") == "video":
            continue
        u = urlsplit(x["url"])
        host = (u.hostname or "").lower()
        if u.scheme != "https" or not (host == "civitai.com" or host.endswith(".civitai.com")) or u.path.lower().endswith(VIDEO_EXT):
            continue
        level = _num(x.get("nsfwLevel")) or 99
        if best is None or (level, i) < best[0]:
            best = ((level, i), x["url"])
    return best[1] if best else ""


def _cover(url, opener=None):
    """下載預覽圖存成封面，回傳 covers/ 裡的檔名；下載或讀不了回 ''（沒有封面不影響查詢結果）。不帶金鑰"""
    from .assets import save_cover_image
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "image/*"})
    open_ = opener or (lambda r: urllib.request.urlopen(r, timeout=TIMEOUT))
    try:
        with open_(req) as r:
            raw = r.read(IMAGE_BYTES + 1)
    except (urllib.error.URLError, OSError, ValueError):
        return ""
    if len(raw) > IMAGE_BYTES:
        return ""
    return save_cover_image(raw).get("file", "")


def cover_file(entry):
    """查過的結果（cached 回的）裡的封面檔；沒有或檔案不在了回 None"""
    from .assets import COVER_DIR
    name = entry.get("cover") if isinstance(entry, dict) and entry.get("found") else None
    if not isinstance(name, str) or not name:
        return None
    f = COVER_DIR / Path(name).name
    return f if f.is_file() else None


def lookup(kind, path, name, opener=None, sleep=time.sleep, memo=None):
    """查一個檔案：算（或拿算過的）SHA256 → 版本 → 模型（標籤、作者、說明）。查到或查無都記起來，回傳 {at, found, info}。
    memo：一次查好幾個時，同一個模型只問一次"""
    from .assets import note_key
    key = get_key()
    if not key:
        raise CivitaiError(tr("srv.civitai.noKey"), fatal=True)
    try:
        sha = lorahash.full(path)
    except OSError:
        raise CivitaiError(tr("srv.civitai.read")) from None
    ver = _call(f"/model-versions/by-hash/{sha}", key, opener, sleep)
    if ver is not None and not isinstance(ver, dict):
        raise CivitaiError(tr("srv.civitai.bad"))
    entry = {"at": int(time.time()), "found": bool(ver)}
    if ver:
        mid, model = _num(ver.get("modelId")), None
        if mid and memo is not None and mid in memo:
            model = memo[mid]
        elif mid:
            try:
                model = _call(f"/models/{mid}", key, opener, sleep)
            except CivitaiError as e:
                if e.fatal:
                    raise
                model = None                              # 模型那邊出錯：版本的資料照樣記
            if memo is not None:
                memo[mid] = model
        entry["info"] = shape(ver, model)
        url = pick_image(ver)
        cover = _cover(url, opener) if url else ""
        if cover:
            entry["cover"] = cover
    _remember(note_key(kind, name), sha, entry, _size(path))
    return entry


# ---------------------------------------------------------------- 一次查這一頁所有沒有資料的（先說要查幾個，確定才查）
def pending(kind):
    """沒有 Civitai 資料、也還沒查過的（StabilityMatrix 的 .cm-info.json 有資料的不算）"""
    from .assets import civitai_info, note_key
    tabs = tables()
    return [it for it in res_scan(kind)
            if not civitai_info(it["path"]) and cached(note_key(kind, it["name"]), it["path"], tabs) is None]


def status():
    return {k: v for k, v in JOB.items() if k != "stop"}


def stop():
    JOB["stop"] = True


def start_batch(kind, items, opener=None, sleep=time.sleep, wait=False):
    """在背景一個一個查（同一時間只有一批）；已經在查回 False。wait：測試用，查完才回來"""
    with _JOB_LOCK:
        if JOB["running"]:
            return False
        JOB.update(running=True, kind=kind, total=len(items), done=0, found=0, missing=0, failed=0, current="",
                   error="", finished=0, stop=False)
    th = threading.Thread(target=_run, args=(kind, list(items), opener, sleep), daemon=True)
    th.start()
    if wait:
        th.join()
    return True


def _run(kind, items, opener, sleep):
    memo = {}
    try:
        for i, it in enumerate(items):
            if i:
                sleep(GAP)
            if JOB["stop"]:                               # 等的時候按了停止也算
                break
            JOB["current"] = it["name"]
            try:
                e = lookup(kind, it["path"], it["name"], opener, sleep, memo)
                JOB["found" if e["found"] else "missing"] += 1
            except CivitaiError as e:
                if e.fatal:
                    JOB["error"] = str(e)
                    break
                JOB["failed"] += 1
            JOB["done"] += 1
    except Exception as e:                                # 不預期的錯誤也要把 running 關掉，不然再也不能查
        JOB["error"] = f"{type(e).__name__}: {e}"
    finally:
        JOB["current"] = ""
        JOB["running"] = False
        JOB["finished"] = time.time()
