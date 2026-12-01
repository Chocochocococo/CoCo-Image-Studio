# -*- coding: utf-8 -*-
"""圖庫索引、查詢與縮圖。
"""

import hashlib
import importlib
import io
import json
import math
import os
import re
import threading
import time
from pathlib import Path

from .state import (C, DB_PATH, DB_WRITE_LOCK, INDEX_LOCK, INDEX_STATE,
                    SETTINGS_APPLY_LOCK, THUMB_DIR, THUMB_W, res_stem)

from i18n import tr


def eagle_sources():
    """圖庫的 Eagle 檔案庫（⚙ 設定 → 圖庫）：[{"path", "folders"}]"""
    try:
        from core.settings import as_eaglelibs
    except ImportError:
        from settings import as_eaglelibs
    return as_eaglelibs(getattr(C, "SCAN_EAGLE", []))


def _folder_names(tree, up=""):
    """Eagle 的資料夾樹 → {id: {"name": 這層, "up": 上層的 id（最上層是空字串）}}，照 Eagle 裡的順序。
    記上層是為了圖庫的資料夾樹與「選上層連子資料夾」（使用者 2026-11-28）；舊的寫法見 _eagle_dirs"""
    out = {}
    for f in tree:
        out[f["id"]] = {"name": f["name"], "up": up}
        out.update(_folder_names(f["children"], f["id"]))
    return out


def _eagle_dirs(raw):
    """eagle_libs.folders → {id: {"name", "up"}}（照 Eagle 裡的順序）。
    2026-11-28 以前存的是 {id: "上層 / 這層"}：照名稱找上層（每次開 CoCo 重新掃描就換成新的寫法；讀不到的檔案庫留著舊的）"""
    try:
        d = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    if not isinstance(d, dict):
        return {}
    by_path = {v: str(k) for k, v in d.items() if isinstance(v, str)}
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out[str(k)] = {"name": str(v.get("name") or ""), "up": str(v.get("up") or "")}
        elif isinstance(v, str):
            head, _, name = v.rpartition(" / ")
            out[str(k)] = {"name": name, "up": by_path.get(head, "") if head else ""}
    return out


def expand_folders(con, values):
    """圖庫的資料夾篩選：Eagle 的資料夾（eagle:id）加上它底下所有的子資料夾（選上層連子資料夾，跟硬碟上的一樣）。
    硬碟上的資料夾在 build_query 照路徑開頭比，不用在這裡展開"""
    want = [v[6:] for v in values if v.startswith("eagle:") and v[6:]]
    if not want:
        return list(values)
    kids = {}
    for (raw,) in con.execute("SELECT folders FROM eagle_libs"):
        for i, d in _eagle_dirs(raw).items():
            kids.setdefault(d["up"], []).append(i)
    out, seen, todo = list(values), set(want), list(want)
    while todo:
        for c in kids.get(todo.pop(), []):
            if c not in seen:
                seen.add(c)
                out.append(f"eagle:{c}")
                todo.append(c)
    return out


def read_eagle(srcs):
    """圖庫的 Eagle 檔案庫 → (要收進圖庫的檔, 讀不到的檔案庫, {檔案庫: {name, folders, items}})。
    跟探索共用讀過的結果（explore.eagle_scan，第一次讀幾萬項要一兩分鐘，之後只讀改過的）。
    讀不到的（外接碟沒插、雲端資料夾還沒同步、不是 Eagle 檔案庫）這輪不動它在圖庫裡的圖"""
    from . import explore
    files, offline, libs = [], [], {}
    con = explore.db()
    try:
        for s in srcs:
            items, err = explore.eagle_scan(con, s)
            info = explore.eagle_info(s["path"]) if not err else {}
            if err or "error" in info:
                print("  [!] " + tr("srv.lib.eagleOff", path=s["path"], e=err or info["error"]))
                offline.append(s["path"])
                continue
            libs[s["path"]] = {"name": info["name"], "folders": _folder_names(info["folders"]), "items": items}
            files += [it["path"] for it in items]
    finally:
        con.close()
    return files, offline, libs


def _store_eagle(con, libs, offline):
    """eagle、eagle_libs 兩個表換成這次讀到的；設定裡拿掉的檔案庫整個清掉，讀不到的留著上次的"""
    keep = set(libs) | set(offline)
    for table in ("eagle", "eagle_libs"):
        for (lib,) in con.execute(f"SELECT DISTINCT lib FROM {table}").fetchall():
            if lib not in keep:
                con.execute(f"DELETE FROM {table} WHERE lib = ?", (lib,))
    for lib, d in libs.items():
        con.execute("DELETE FROM eagle WHERE lib = ?", (lib,))
        con.executemany("INSERT OR REPLACE INTO eagle(path, lib, eid, folders, tags, url) VALUES (?,?,?,?,?,?)",
                        [(it["path"], lib, it["eagle"], json.dumps(it["folders"]), json.dumps(it["tags"], ensure_ascii=False),
                          it["url"]) for it in d["items"]])
        con.execute("INSERT OR REPLACE INTO eagle_libs(lib, name, folders) VALUES (?,?,?)",
                    (lib, d["name"], json.dumps(d["folders"], ensure_ascii=False)))
    con.commit()


def run_index(quiet=False):
    """呼叫 gallery_index 做一次增量掃描（設定的資料夾，加上 Eagle 檔案庫裡選到的圖）"""
    import contextlib
    import gallery_index as GI

    if not INDEX_LOCK.acquire(blocking=False):
        return {"error": tr("srv.lib.indexing")}
    INDEX_STATE.update(running=True, msg=tr("srv.lib.scanning"))
    try:
        with SETTINGS_APPLY_LOCK:
            importlib.reload(C)      # 設定可能剛剛才改過
            scan_dirs = list(C.SCAN_DIRS)
            eagles = eagle_sources()
        GI.SCAN_DIRS = scan_dirs     # 這行不補的話會一直掃舊資料夾
        GI.DB_PATH = DB_PATH
        GI.REBUILD = False
        # quiet：掃描印的進度不要出現在主控台（設定頁存檔、測試）
        out = contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext()
        with out:
            files, offline, libs = read_eagle(eagles) if eagles else ([], [], {})
        with DB_WRITE_LOCK:
            con = GI.open_db()
            try:
                con.execute("PRAGMA journal_mode=WAL")
                con.execute("PRAGMA busy_timeout=30000")
                with out:
                    st = GI.scan(con, GI.SCAN_DIRS, files, offline)
                _store_eagle(con, libs, offline)
            finally:
                con.close()
        msg = tr("srv.lib.done", added=st['added'], updated=st['updated'], skipped=st['skipped'], removed=st['removed'])
        INDEX_STATE.update(msg=msg, at=time.time())
        from . import nsfw
        nsfw.rescanned()             # 上次找不到的檔下次再試；新的圖等下一個小時或「立刻分級」（使用者要求 2026-11-25）
        return {"ok": True, **st, "msg": msg}
    except Exception as e:
        INDEX_STATE["msg"] = tr("srv.app.indexErr", e=e)
        return {"error": str(e)}
    finally:
        INDEX_STATE["running"] = False
        INDEX_LOCK.release()


def _in_scan_roots(path):
    """在不在圖庫掃描的資料夾底下（只比字串，不碰硬碟；跟 gallery_index.scan 刪舊資料的比法一樣）"""
    norm = lambda x: os.path.normcase(os.path.abspath(str(x)))      # noqa: E731
    p = norm(path)
    return any(p.startswith(norm(r).rstrip("\/") + os.sep) for r in C.SCAN_DIRS)


def index_new(path):
    """生成完的一張圖馬上收進圖庫（工作行程回報「生成完」時，worker_client 呼叫），回傳圖庫的 id（沒收回 None）。
    使用者回報 2026-11-25：以前每出一張，前端都叫整個圖庫重新掃描（連同 Eagle 檔案庫，七千張約 0.5 秒），
    生成完要多等一兩秒圖才出來；現在只收這一張（幾毫秒），整批結束前端才整個掃一次補漏。
    只收在掃描範圍裡的（不然下次整個掃描又會拿掉）；已經收過、檔案沒改的不動（保留評星）。縮圖在背景先做好"""
    import sqlite3
    try:
        import gallery_index as GI
    except ImportError:
        from core import gallery_index as GI
    p = Path(path or "")
    if not p.suffix or not _in_scan_roots(p) or not p.is_file():
        return None
    with DB_WRITE_LOCK:
        con = sqlite3.connect(DB_PATH, timeout=30)
        con.row_factory = sqlite3.Row
        try:
            con.execute("PRAGMA busy_timeout=30000")
            old = con.execute("SELECT mtime FROM images WHERE path = ?", (str(p),)).fetchone()
            if not (old and abs(old["mtime"] - p.stat().st_mtime) < 1e-6):
                if not GI.index_file(con, p):           # 已經有的那列：評星不動（UPSERT 不改 rating）
                    return None
                con.commit()
            row = con.execute("SELECT id, path, mtime FROM images WHERE path = ?", (str(p),)).fetchone()
        finally:
            con.close()
    if not row:
        return None
    threading.Thread(target=_thumb_quietly, args=({"path": row["path"], "mtime": row["mtime"]},), daemon=True,
                     name="coco-thumb").start()
    return row["id"]


def _thumb_quietly(row):
    try:
        make_thumb(row)
    except Exception:
        pass                       # 做不出來的，前端要的時候照原本的路再做一次、說清楚


# ---------------------------------------------------------------- 查詢
def _vals(p, key):
    """篩選值可以是一個字串或一串（網址重複帶同一個參數），統一成清單"""
    v = p.get(key)
    items = v if isinstance(v, (list, tuple)) else [v]
    return [str(x) for x in items if x not in (None, "")]


_LORA_IN = ("EXISTS (SELECT 1 FROM json_each(CASE WHEN json_valid(loras) "
            "THEN loras ELSE '[]' END) j "
            "WHERE coco_stem(json_extract(j.value, '$.file')) IN ({}))")

# 在這個資料夾裡或它底下（子資料夾一起）。原字串與小寫各比一次：SQLite 的 lower() 只轉英文字母，
# 照原字串比，路徑裡有 É 這種字母時才不會找不到；小寫那組讓大小寫不同的寫法（設定裡打的 c:\ 與掃到的 C:\）也算
_UNDER = ("(folder = ? OR substr(folder, 1, ?) IN (?, ?) "
          "OR lower(folder) = ? OR substr(lower(folder), 1, ?) IN (?, ?))")


def _under_args(path):
    base = str(path).replace("/", "\\").rstrip("\\")     # 圖庫記的路徑是反斜線（gallery_index 的 str(f.parent)）
    out = []
    for s in (base, base.lower()):
        out += [s, len(s) + 1, s + "\\", s + "/"]
    return out


def build_query(p):
    """依篩選條件組出 SQL

    q：空格或逗號分開的詞都要出現；前面加 - 的詞要不出現。
    model / folder / root：可以多個，符合任一個就算（一張圖只會有一個模型）。
    folder 連底下的子資料夾一起（使用者 2026-11-28：來源與資料夾合成一棵樹）；Eagle 的資料夾要先 expand_folders 加上子資料夾。
    lora：可以多個；lora_mode=any 是任一個，其他（預設）是全部都要有。
    """
    where, args = [], []

    include, exclude = fts_terms(p.get("q"))
    if include:
        where.append(
            "id IN (SELECT rowid FROM images_fts WHERE images_fts MATCH ?)")
        args.append(" ".join(include))
    for term in exclude:
        where.append(
            "id NOT IN (SELECT rowid FROM images_fts WHERE images_fts MATCH ?)")
        args.append(term)

    # 模型與 LoRA 用 coco_stem 比對（連線要先註冊，見 state.db）：
    # 短名、完整路徑、有沒有副檔名都算同一個
    models = [res_stem(m) for m in _vals(p, "model")]
    if models:
        where.append(f"coco_stem(model) IN ({','.join('?' * len(models))})")
        args += models
    loras = [res_stem(x) for x in _vals(p, "lora")]
    if loras and p.get("lora_mode") == "any":
        where.append(_LORA_IN.format(",".join("?" * len(loras))))
        args += loras
    else:
        for x in loras:
            where.append(_LORA_IN.format("?"))
            args.append(x)
    # 來源：掃描的根目錄（CoCo 的 outputs、Forge 的 Text2Img…）底下的所有圖（介面 2026-11-28 起改用資料夾樹的 folder）
    roots = _vals(p, "root")
    if roots:
        where.append("(" + " OR ".join(_UNDER for _ in roots) + ")")
        for root in roots:
            args += _under_args(root)
    if p.get("sampler"):
        where.append("sampler = ?")
        args.append(p["sampler"])
    # 資料夾：硬碟上的資料夾（含 Eagle 檔案庫本身）照 folder 欄的開頭比，子資料夾一起；Eagle 的資料夾（eagle:資料夾 id）
    # 照 eagle 表記的——一張圖可以在好幾個 Eagle 資料夾裡，硬碟上卻都在 images\編號.info；eagle0:檔案庫＝那個檔案庫裡沒放進任何資料夾的
    folders = _vals(p, "folder")
    if folders:
        disk = [f for f in folders if not f.startswith(("eagle:", "eagle0:"))]
        eids = [f[6:] for f in folders if f.startswith("eagle:")]
        bare = [f[7:] for f in folders if f.startswith("eagle0:")]
        parts = []
        for f in disk:
            parts.append(_UNDER)
            args += _under_args(f)
        if eids:
            parts.append(f"path IN (SELECT e.path FROM eagle e, json_each(e.folders) j WHERE j.value IN ({','.join('?' * len(eids))}))")
            args += eids
        if bare:
            parts.append(f"path IN (SELECT path FROM eagle WHERE folders = '[]' AND lib IN ({','.join('?' * len(bare))}))")
            args += bare
        where.append("(" + " OR ".join(parts) + ")")

    # 評分：勾哪幾個星級就是哪幾個（可以複選），0＝未評分。舊網址的 -1 也是未評分
    stars = sorted({0 if v == "-1" else int(v) for v in _vals(p, "rating")
                    if v.lstrip("-").isdigit() and -1 <= int(v) <= 5})
    if stars:
        where.append(f"COALESCE(rating, 0) IN ({','.join('?' * len(stars))})")
        args += stars

    # 分級（server/nsfw.py，手動設的優先）：0 一般、1 輕度、2 限制，u＝尚未判斷或無法判斷；可以複選（使用者要求 2026-11-25）
    lv = _vals(p, "nsfw")
    nums = sorted({int(v) for v in lv if v in ("0", "1", "2")})
    parts = [f"COALESCE(nsfw_set, nsfw) IN ({','.join('?' * len(nums))})"] if nums else []
    args += nums
    if "u" in lv:
        parts.append("COALESCE(nsfw_set, nsfw, -1) = -1")
    if parts:
        where.append("(" + " OR ".join(parts) + ")")

    if p.get("orient") == "portrait":
        where.append("height > width")
    elif p.get("orient") == "landscape":
        where.append("width > height")
    elif p.get("orient") == "square":
        where.append("width = height")

    if p.get("noparam") == "1":
        where.append("prompt = ''")

    # 勝出：任何一個比較組裡標了勝出的圖（比較組用路徑記，這裡照路徑比對，不分大小寫）
    if p.get("win") == "1":
        from .compare import winner_paths
        wins = winner_paths()
        if wins:
            where.append(f"lower(path) IN ({','.join('?' * len(wins))})")
            args += wins
        else:
            where.append("0")

    sort = {
        "new": "mtime DESC", "old": "mtime ASC",
        "rating": "rating DESC, mtime DESC",
        "name": "filename ASC",
    }.get(p.get("sort") or "new", "mtime DESC")

    # 生成頁的牆開著篩選時（keep_new＝這次改篩選的時間，秒）：之後才生成的圖不管符不符合都列出——使用者選的（2026-10-10）：
    # 生成時一定看得到結果，例如篩「4 顆星以上」時剛生成、還沒評分的圖不會不見。照時間排，新圖自然在最前面。
    # 從改篩選的時間算、不是從開 CoCo 算（使用者回報：取消再重新篩選，之前的新圖要當成舊圖照篩選）
    since = _since(p.get("keep_new"))
    if where and since:
        return " WHERE ((" + ") AND (".join(where) + ") OR mtime >= ?)", args + [since], sort

    sql = " WHERE " + " AND ".join(where) if where else ""
    return sql, args, sort


def _since(v):
    """keep_new 的時間（秒）；不是正的數字就當沒帶"""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) and x > 0 else None


_NUM = re.compile(r"(\d+)")


def _natural(name):
    """同一層的資料夾照名字排：數字照大小（第 2 集在第 10 集前面），不分大小寫"""
    return [int(x) if i % 2 else x.lower() for i, x in enumerate(_NUM.split(str(name)))]


def _parts(path):
    return [x for x in re.split(r"[\\/]+", str(path)) if x]


def _disk_node(root, counts):
    """一個圖庫資料夾的樹。counts：{資料夾: 只算那一層的張數}；每一層的 c 含子資料夾（跟篩選的比法一樣）"""
    base = str(root).rstrip("\\/")
    rp = [x.lower() for x in _parts(base)]
    top = {"v": str(root), "name": (_parts(base) or [base])[-1], "c": 0, "kids": {}}
    for folder, c in counts.items():
        fp = _parts(folder)
        if [x.lower() for x in fp[:len(rp)]] != rp:
            continue
        top["c"] += c
        node, sub = top, fp[len(rp):]
        for i, name in enumerate(sub):
            node = node["kids"].setdefault(name.lower(), {"v": base + "\\" + "\\".join(sub[:i + 1]), "name": name, "c": 0, "kids": {}})
            node["c"] += c

    def done(n):
        n["kids"] = sorted((done(k) for k in n["kids"].values()), key=lambda k: _natural(k["name"]))
        return n
    return done(top)


def _eagle_node(lib, name, dirs, imgs):
    """一個 Eagle 檔案庫的樹：照 Eagle 裡的資料夾與順序，只列有圖的；每一層的 c 是它與子資料夾裡的圖（同一張只算一次）。
    imgs：每一張圖記的資料夾 id；沒放進資料夾的另外一項（eagle0:檔案庫）"""
    import collections
    up = {i: d["up"] for i, d in dirs.items()}
    count, bare = collections.Counter(), 0
    for ids in imgs:
        if not ids:
            bare += 1
            continue
        seen = set()
        for i in ids:
            while i and i not in seen:          # 連上層一起算；資料夾記錯成互為上層時不會繞不出來
                seen.add(i)
                i = up.get(i, "")
        count.update(seen)
    nodes = {i: {"v": f"eagle:{i}", "name": dirs[i]["name"] if i in dirs else i, "c": count[i], "eagle": name, "kids": []}
             for i in count}
    kids = []
    for i in [*dirs, *(i for i in count if i not in dirs)]:     # Eagle 裡的順序；清單裡沒有的（剛刪掉的資料夾）排最後
        if i in nodes:
            p = up.get(i, "")
            (nodes[p]["kids"] if p in nodes else kids).append(nodes[i])
    if bare:
        kids.append({"v": f"eagle0:{lib}", "name": "", "c": bare, "eagle": name, "bare": True, "kids": []})
    return {"v": str(lib), "name": name, "c": len(imgs), "eagle": name, "lib": True, "kids": kids}


def lib_facets(con, roots, eagle_libs=()):
    """新介面圖庫的篩選清單：模型、LoRA、資料夾樹，各附張數

    模型與 LoRA 依 res_stem 合併（同一個模型有的圖寫短名、有的寫完整路徑），
    顯示名稱取最常出現的那個寫法、去掉路徑與副檔名。
    folders 是一棵樹（使用者 2026-11-28：以前的「來源」與「資料夾」合成一個）：最上層照設定的順序是圖庫資料夾（roots）、
    再來是 Eagle 檔案庫（eagle_libs）；底下的資料夾照名字排，每一層的 c 含子資料夾，選了也連子資料夾一起找。
    圖庫資料夾在另一個圖庫資料夾裡面時，兩個地方都列。Eagle 的圖不列硬碟上的資料夾（images\\編號.info），
    改列 Eagle 的資料夾（eagle:id）與「沒放進資料夾的」（eagle0:檔案庫）
    """
    import collections
    models, loras = collections.Counter(), collections.Counter()
    shown = collections.defaultdict(collections.Counter)
    disk = collections.Counter()
    eg_imgs = collections.defaultdict(list)
    eg = {r[0]: (r[1], r[2]) for r in con.execute("SELECT path, lib, folders FROM eagle")}
    total = 0
    for model, lora_json, folder, path in con.execute(
            "SELECT model, loras, folder, path FROM images"):
        total += 1
        if model:
            k = res_stem(model)
            models[k] += 1
            shown[("m", k)][str(model).replace("\\", "/").rsplit("/", 1)[-1]] += 1
        try:
            items = json.loads(lora_json or "[]")
        except (TypeError, ValueError):
            items = []
        seen = set()
        for it in items if isinstance(items, list) else []:
            f = it.get("file") if isinstance(it, dict) else None
            k = res_stem(f)
            if k and k not in seen:          # 同一張圖重複列同一個 LoRA 只算一次
                seen.add(k)
                loras[k] += 1
                shown[("l", k)][str(f).replace("\\", "/").rsplit("/", 1)[-1]] += 1
        e = eg.get(path)
        if e:
            eg_imgs[e[0]].append(json.loads(e[1]))       # _store_eagle 寫的，一定是字串的陣列
        elif folder:
            disk[folder] += 1

    def named(counter, kind):
        out = []
        for k, c in counter.most_common():
            name = shown[(kind, k)].most_common(1)[0][0]
            for ext in (".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf"):
                if name.lower().endswith(ext):
                    name = name[: -len(ext)]
            out.append({"v": k, "name": name, "c": c})
        return out

    from .compare import winner_paths
    wins = winner_paths()
    won = 0
    for i in range(0, len(wins), 500):
        part = wins[i:i + 500]
        won += con.execute(f"SELECT COUNT(*) FROM images WHERE lower(path) IN ({','.join('?' * len(part))})", part).fetchone()[0]

    libs = {r[0]: (r[1], r[2]) for r in con.execute("SELECT lib, name, folders FROM eagle_libs")}

    def lib_name(lib):
        """還沒讀到過的檔案庫（加了之後一直離線）照資料夾名稱"""
        return libs[lib][0] if lib in libs else Path(str(lib)).name.rsplit(".library", 1)[0]

    def inside(path, base):
        return [x.lower() for x in _parts(path)[:len(_parts(base))]] == [x.lower() for x in _parts(base)]

    # 檔案庫剛好在圖庫資料夾裡：硬碟那邊列成一個資料夾（選了＝整個檔案庫，跟篩選的比法一樣），不列它的 images\編號.info
    # （掃描時連 Eagle 的縮圖也會當成一般的圖收進來，它們的資料夾一樣併進檔案庫這一個）
    for f in [f for f in disk if any(inside(f, lib) for lib in eagle_libs)]:
        lib = next(lib for lib in eagle_libs if inside(f, lib))
        disk[lib] += disk.pop(f)
    for lib, imgs in eg_imgs.items():
        if any(inside(lib, r) for r in roots):
            disk[lib] += len(imgs)
    tree = [_disk_node(r, disk) for r in roots]
    # 不在任何圖庫資料夾裡的（照理不會有：掃描時會拿掉）也列出來，篩選時才找得到
    stray = [f for f in disk if not any(inside(f, r) for r in roots)]
    tree += [{"v": f, "name": (_parts(f) or [f])[-1], "c": disk[f], "kids": []} for f in sorted(stray, key=_natural)]
    tree += [_eagle_node(lib, lib_name(lib), _eagle_dirs(libs[lib][1]) if lib in libs else {}, eg_imgs.get(lib, []))
             for lib in eagle_libs]
    return {"total": total, "winners": won,
            "models": named(models, "m"), "loras": named(loras, "l"), "folders": tree}


def fts_terms(q):
    """把使用者輸入拆成 FTS 片語：(要出現的, 要排除的)

    每個詞都包成片語，避免引號、括號、星號被當成語法而報錯。
    詞尾的 * 保留為前綴搜尋；詞前面的 - 代表排除。
    """
    import re as _re
    include, exclude = [], []
    for t in _re.split(r"[\s,]+", (q or "").strip()):
        neg = len(t) > 1 and t.startswith("-")
        if neg:
            t = t[1:]
        star = t.endswith("*")
        t = t.strip('"*()').replace('"', "")
        if not t:
            continue
        (exclude if neg else include).append(f'"{t}"' + ("*" if star else ""))
    return include, exclude


# ---------------------------------------------------------------- 縮圖
# 縮圖格式改變時就加一，舊快取會自動作廢（檔名不同）。
#   2：有透明度的圖改存 WebP。之前一律轉 RGB 存 JPEG，透明處底下殘留的
#      像素顏色會露出來——實測去背圖的透明區底下是紫色 (125, 93, 152)。
#   3：全部改 WebP，只留一種格式。實測 60 張平均 35.5 KB（JPEG 45.5 KB），
#      編碼每張約 26 ms（JPEG 1.4 ms），縮圖是看到才做，所以感覺不出來。
THUMB_VERSION = 3


def thumb_ver(path, mtime):
    """縮圖網址的版本碼：取自路徑與檔案時間，同一秒建立的檔案也不會撞號。
    索引重建後 id 會重新分配，靠這個才不會拿到別張圖的快取。
    也算進縮圖寬度：設定裡改了寬度（重開後生效），網址跟著變，瀏覽器才不會繼續用舊縮圖。"""
    return hashlib.sha1(f"{path}|{mtime}|{THUMB_W}".encode("utf-8")).hexdigest()[:10]


def thumb_path(row):
    key = f"{row['path']}|{row['mtime']}|{THUMB_W}"
    h = hashlib.sha1(key.encode("utf-8")).hexdigest()[:20]
    return THUMB_DIR / f"v{THUMB_VERSION}-{h}.webp"


def _has_transparency(im):
    """真的有透明的地方才算；整張 alpha 都是 255 的 RGBA 就是不透明的圖。

    很多生圖工具存 alpha 全滿的 RGBA，那種縮圖存 RGB，不必多帶一個 alpha。
    """
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        return im.convert("RGBA").getchannel("A").getextrema()[0] < 255
    return False


def make_thumb(row):
    from PIL import Image
    out = thumb_path(row)
    if out.exists():
        return out
    THUMB_DIR.mkdir(exist_ok=True)
    src = Path(row["path"])
    if not src.exists():
        return None
    with Image.open(src) as im:
        alpha = _has_transparency(im)
        im = im.convert("RGBA" if alpha else "RGB")
        w, h = im.size
        if w > THUMB_W:
            im = im.resize((THUMB_W, max(1, round(h * THUMB_W / w))),
                           Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "WEBP", quality=82, method=4)
    # 先寫到暫存檔再換名字：生成完在背景先做縮圖（index_new）時，前端可能同時來要同一張，不能讀到寫一半的檔
    tmp = out.with_name(f"{out.stem}.{threading.get_ident()}.tmp")
    tmp.write_bytes(buf.getvalue())
    os.replace(tmp, out)
    return out


# ---------------------------------------------------------------- 在資料夾中顯示
def open_folder(path):
    """打開資料夾本身（設定畫面的「打開」：CoCo 的模型資料夾）"""
    import os
    import subprocess
    if os.name == "nt":
        os.startfile(str(path))
    else:
        subprocess.Popen(["xdg-open", str(path)])


def reveal(path):
    """打開檔案所在的資料夾並選取它。

    Windows 用殼層的 SHOpenFolderAndSelectItems：資料夾已經開著的話沿用那個視窗、
    帶到前面再選取；直接叫 explorer /select 每次都開新視窗，已開著的那個不會跟著選。
    殼層呼叫失敗才退回 explorer /select。其他系統只能打開資料夾。
    """
    import os
    import subprocess
    f = Path(path)
    if os.name != "nt":
        subprocess.Popen(["xdg-open", str(f.parent)])
        return "folder"
    try:
        import ctypes
        from ctypes import wintypes
        shell32, ole32 = ctypes.windll.shell32, ctypes.windll.ole32
        shell32.ILCreateFromPathW.restype = ctypes.c_void_p
        shell32.ILCreateFromPathW.argtypes = [wintypes.LPCWSTR]
        shell32.ILFree.argtypes = [ctypes.c_void_p]
        shell32.SHOpenFolderAndSelectItems.argtypes = [ctypes.c_void_p, wintypes.UINT, ctypes.c_void_p, wintypes.DWORD]
        shell32.SHOpenFolderAndSelectItems.restype = ctypes.c_long
        ole32.CoInitialize(None)
        try:
            pidl = shell32.ILCreateFromPathW(str(f))
            if not pidl:
                raise OSError("ILCreateFromPathW")
            try:
                hr = shell32.SHOpenFolderAndSelectItems(pidl, 0, None, 0)
            finally:
                shell32.ILFree(pidl)
            if hr != 0:
                raise OSError(f"SHOpenFolderAndSelectItems {hr:#x}")
        finally:
            ole32.CoUninitialize()
        return "shell"
    except (OSError, AttributeError):
        subprocess.Popen(f'explorer /select,"{f}"')
        return "explorer"
