# -*- coding: utf-8 -*-
"""
nsfw.py —— 圖庫的 NSFW 分級（使用者要求 2026-11-25）

**分級。** 打標台的 WD14（core/wdtagger.py 的 ratings）本來就會給每張圖四個分級的機率
（general／sensitive／questionable／explicit），取最高的：general＝一般（0）、sensitive＝輕度（1）、
questionable 與 explicit＝限制（2）；最高的也不到 MIN_CONF 時不猜，記成無法判斷（-1）。存在 gallery.db 的 images：nsfw（自動）、nsfw_mt（判斷時檔案的修改時間，
檔案改過就重判）、nsfw_set（使用者手動設的，優先）。讀不了的圖記 -1，檔案改了才再試；
檔案暫時不在的（外接碟沒插）這次開著時跳過、下次掃描圖庫（kick）再試。

**什麼時候判斷。** 只有設定開了模糊（NSFW_BLUR 不是 off）才判斷：要用顯示卡，沒開就不花；輕量安裝不判斷（只有 CPU）。
開 CoCo 時看一次，之後每 EVERY 秒（一小時）看一次；圖庫「⋯」的「立刻分級」、設定改了（kick）馬上看
（使用者要求 2026-11-25：以前每 10 秒看一次、圖庫每次掃描都馬上排進去）。有還沒判斷的就一批 BATCH 張交給工作行程（新的圖先），
一批接一批做完為止。生圖中、生圖結束後 QUIET 秒內、訓練中都先等（每 BUSY_RETRY 秒再看，不等到下一個小時），所以不會拖慢生圖；
工作行程每一批生圖開始時會讓出打標籤模型（core/worker.py 的 _release_tagger），最後一批做完也馬上卸載（release）。
連續出錯 MAX_FAILS 次就等下一個小時或 kick 再試。

**模糊在前端做**（web/js/nsfw.js）：這裡只給每張圖的分級（levels）與進度（status）；ver 變了前端才重抓分級。
"""

import json
import sqlite3
import threading
import time
from pathlib import Path

from i18n import tr
from .state import DB_WRITE_LOCK, SET
from . import state

MODES = ("off", "restricted", "sensitive")      # 不模糊／只模糊限制級／輕度以上都模糊
LEVEL = {"general": 0, "sensitive": 1, "questionable": 2, "explicit": 2}
UNREADABLE = -1          # 讀不了，或模型沒把握（見 level_of）
MIN_CONF = 0.35
BATCH = 16
EVERY = 3600
BUSY_RETRY = 30
QUIET = 30
RETRY = 30
MAX_FAILS = 3

ST = {"running": False, "wait": "", "error": "", "next": 0}     # next：下次自動看的時間（time.time()，0＝馬上或在做）
_VER = [1]
_GONE = set()            # 這次開著時找不到檔案的 id（不一直重試，掃描圖庫後清掉）
_EV = threading.Event()
_THREAD = [None]
_WORKER = [None]
_LAST_BUSY = [0.0]


def mode():
    v = (SET.load() or {}).get("NSFW_BLUR")
    return v if v in MODES else "off"


def level_of(probs):
    """四個分級的機率 → 0／1／2；一個都認不得（不是 WD v3 的分級）算讀不了。
    最高的也不到 MIN_CONF：模型沒把握（實測 2026-11-25：合成的漸層圖四個都在 0.1～0.28，取最高的會變成 questionable、
    被當成限制級），記成無法判斷（-1，不模糊，使用者可以手動設）"""
    known = {k: v for k, v in (probs or {}).items() if k in LEVEL}
    if not known:
        return UNREADABLE
    top = max(known, key=known.get)
    return LEVEL[top] if known[top] >= MIN_CONF else UNREADABLE


def _db():
    con = sqlite3.connect(state.DB_PATH, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA busy_timeout=30000")
    return con


def _todo(con, cols, limit=None):
    """還沒判斷的（或檔案改過的），跳過這次找不到檔案的；新的圖先"""
    sql = (f"SELECT {cols} FROM images WHERE (nsfw IS NULL OR nsfw_mt IS NOT mtime) "
           "AND id NOT IN (SELECT value FROM json_each(?))")
    args = [json.dumps(sorted(_GONE))]
    if limit:
        sql += " ORDER BY id DESC LIMIT ?"
        args.append(limit)
    return con.execute(sql, args)


def run_batch(con, ask, model):
    """判斷一批。ask(model, paths, release) → {ready, ratings: [每張 {分級: 機率} 或 None]}（工作行程的 rating）；
    release：這是最後一批，做完馬上卸載打標籤模型（使用者要求 2026-11-25：沒有圖要分級時不要留著佔顯示卡，
    不等閒置 2 分鐘）。回傳這批幾張（0＝沒有要做的）；工作行程回失敗丟 RuntimeError"""
    rows = []
    while not rows:
        # 最新的一批檔案都不在（外接碟沒插）：接著往下找，不要空等一輪
        found = _todo(con, "id, path, mtime", BATCH).fetchall()
        if not found:
            return 0
        for r in found:
            if Path(r["path"]).is_file():
                rows.append(r)
            else:
                _GONE.add(r["id"])
    last = _todo(con, "COUNT(*)").fetchone()[0] <= len(rows)     # 剩下的就是這幾張（找不到檔的已經不算）
    _judge(con, ask, model, rows, last)
    return len(rows)


def _judge(con, ask, model, rows, release):
    """交給工作行程判斷這幾列（id、path、mtime）、存起來；工作行程回失敗丟 RuntimeError"""
    got = ask(model, [r["path"] for r in rows], release=release)
    if not got.get("ready"):
        raise RuntimeError(got.get("why") or tr("srv.nsfw.fail"))
    res = list(got.get("ratings") or [])
    res += [None] * (len(rows) - len(res))
    with DB_WRITE_LOCK:
        # mtime 也要對：等模型時檔案被改了，這次的結果不算（下一輪重判）
        con.executemany("UPDATE images SET nsfw = ?, nsfw_mt = ? WHERE id = ? AND mtime IS ?",
                        [(level_of(p), r["mtime"], r["id"], r["mtime"]) for r, p in zip(rows, res)])
        con.commit()
    _VER[0] += 1


def rate_ids(con, ids, ask):
    """AI 助理（server/mcp.py）看生成結果時，這幾張還沒判斷的馬上判斷：不然新圖要等下一個小時，
    AI 就看不到一般級的縮圖。照背景判斷的規矩：沒開模糊、輕量安裝、沒有模型、訓練中都不判斷（回 0）；
    手動設過分級的不用判斷。做完馬上卸載打標籤模型。回傳判斷了幾張；工作行程回失敗丟 RuntimeError"""
    ids = [int(i) for i in ids]
    if not ids or mode() == "off":
        return 0
    from . import dataset, install, train
    if install.lite() or train.busy():
        return 0
    model = dataset.model_dir()
    if not model:
        return 0
    rows = [r for r in con.execute(
        "SELECT id, path, mtime FROM images WHERE id IN (SELECT value FROM json_each(?)) "
        "AND nsfw_set IS NULL AND (nsfw IS NULL OR nsfw_mt IS NOT mtime)", (json.dumps(ids),))
            if Path(r["path"]).is_file()]
    if not rows:
        return 0
    _judge(con, ask, model, rows, True)
    return len(rows)


def _blocked(worker):
    """現在先不判斷的原因（空字串＝可以）：訓練中、生圖中或剛生完"""
    from . import train
    if train.busy():
        return "train"
    if worker.busy():
        _LAST_BUSY[0] = time.monotonic()
        return "gen"
    if time.monotonic() - _LAST_BUSY[0] < QUIET:
        return "gen"
    return ""


def step(worker, ask=None):
    """看一次，能判斷就判斷一批。回傳這次判斷了幾張（0＝沒事做或要等，原因在 ST["wait"]）"""
    if mode() == "off":
        ST.update(running=False, wait="")
        return 0
    from . import dataset, install
    if install.lite():
        # 輕量安裝不自動判斷（使用者要求 2026-11-25）：只有 CPU，實測每張約 1.3 秒，兩千張要四十幾分鐘、CPU 一直滿載；
        # 打標籤本來也擋掉了、模型下載不了。模糊顯示與手動設的分級照樣有效
        ST.update(running=False, wait="lite")
        return 0
    model = dataset.model_dir()
    if not model:
        ST.update(running=False, wait="model")
        return 0
    why = _blocked(worker)
    if why:
        ST.update(running=False, wait=why)
        return 0
    con = _db()
    try:
        ST.update(running=True, wait="")
        n = run_batch(con, ask or worker.ask_rating, model)
    finally:
        con.close()
    ST.update(running=bool(n), error="")
    return n


def pause(fails):
    """這一輪沒判斷到圖之後要等幾秒：出錯 RETRY（連續 MAX_FAILS 次就等下一個小時）；
    有圖要判斷、只是在生圖或訓練 BUSY_RETRY（結束後接著做）；做完了、沒開、沒有模型、輕量安裝 EVERY"""
    if fails:
        return EVERY if fails >= MAX_FAILS else RETRY
    return BUSY_RETRY if ST["wait"] in ("gen", "train") else EVERY


def _loop(worker):
    fails = 0
    while True:
        try:
            n = step(worker)
            fails = 0
        except Exception as e:
            n = 0
            fails += 1
            ST.update(running=False, error=f"{type(e).__name__}: {e}"[:300])
        if n:
            continue                         # 還有就接著做
        wait = pause(fails)
        if fails >= MAX_FAILS:
            fails = 0
        ST["next"] = time.time() + wait
        _EV.wait(wait)
        _EV.clear()
        ST["next"] = 0


def start(worker):
    """伺服器啟動時呼叫一次：背景判斷的執行緒"""
    _WORKER[0] = worker
    if _THREAD[0] is None:
        _THREAD[0] = threading.Thread(target=_loop, args=(worker,), daemon=True)
        _THREAD[0].start()


def rescanned():
    """圖庫掃描過：找不到的檔案下次再試、前端重抓分級（不馬上判斷，等下一個小時或「立刻分級」）"""
    _GONE.clear()
    _VER[0] += 1


def kick():
    """設定改了、按了「立刻分級」：找不到的檔案再試一次、前端重抓分級、馬上看一次"""
    rescanned()
    _EV.set()


def run_now(con):
    """圖庫「⋯」的「立刻分級」：馬上看一次。回傳 {left: 要判斷幾張, why: 不能判斷的原因（lite／model），gen: 正在生圖或訓練}，
    給前端說一句話（判斷本身在背景執行緒）"""
    from . import dataset, install
    left = _todo(con, "COUNT(*)").fetchone()[0]
    why = "lite" if install.lite() else "" if dataset.model_dir() else "model"
    busy = False
    if not why and left:
        from . import train
        busy = bool(train.busy() or (_WORKER[0] and _WORKER[0].busy()))
        kick()
    return {"left": left, "why": why, "busy": busy}


def levels(con):
    """輕度與限制的圖（手動設的優先）：{"1": [id…], "2": [id…]}；一般、還沒判斷、讀不了的不列"""
    out = {"1": [], "2": []}
    for r in con.execute("SELECT id, COALESCE(nsfw_set, nsfw) AS lv FROM images WHERE COALESCE(nsfw_set, nsfw) IN (1, 2)"):
        out[str(r["lv"])].append(r["id"])
    return out


def status(con):
    total = con.execute("SELECT COUNT(*) FROM images").fetchone()[0]
    left = _todo(con, "COUNT(*)").fetchone()[0]
    return {"mode": mode(), "total": total, "left": left, "ver": _VER[0], **ST}


def set_level(con, ids, level):
    """手動設分級：0／1／2，None＝改回自動判斷。回傳改了幾張"""
    if level is not None and level not in (0, 1, 2):
        raise ValueError(tr("srv.nsfw.badLevel"))
    ids = [int(i) for i in ids]
    with DB_WRITE_LOCK:
        # rowcount 是這幾列（total_changes 會把全文搜尋的觸發器也算進去）
        n = con.executemany("UPDATE images SET nsfw_set = ? WHERE id = ?", [(level, i) for i in ids]).rowcount
        con.commit()
    _VER[0] += 1
    return n
