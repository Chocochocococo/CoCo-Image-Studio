# -*- coding: utf-8 -*-
"""
mcporg.py —— AI 助理（MCP）整理圖庫（docs/MCP_PLAN.md §5 的 B；使用者要求 2026-11-26：「我其實不太擅長整理這些東西」）

AI 用的是 CoCo 圖庫本來就有的整理方式：資料夾（搬移）、評分、分級、比較組，加上「探索」的找相似；不另外做新的整理方式。
工具由 server/mcp.py 的 handle 轉來（這裡的 TOOLS）。開關是 MCP_ORGANIZE（預設開，跟著 MCP_ENABLED）：
關掉時會改東西的（評分、分級、比較組、預覽、搬移、復原）一律拒絕；看的（資料夾、統計、找相似）照常，跟找圖一樣。

**資料夾用名稱，不用路徑。** 圖庫掃描的資料夾（⚙ 設定 → 圖庫）各用資料夾名稱當開頭（重名的加「 (2)」），底下的寫成
「outputs/角色/A」。AI 拿不到完整路徑，也只能搬到這些資料夾或它們底下新建的子資料夾（resolve_folder：不能 ..、
不能是 Eagle 檔案庫或 CoCo 自己的資料夾、資料夾連結指到外面的也不行）。Eagle 的圖不搬（CoCo 對 Eagle 唯讀），
只能評分、設分級、放比較組（這些都只記在 CoCo）。

**搬之前一定先預覽。** organize_preview 把計畫（每組：目的地＋圖片編號或篩選條件）換成確定的圖片清單，記下每張的路徑與
修改時間，回傳計畫編號；organize_apply 只執行預覽過、沒過期（PLAN_TTL）、沒執行過的，而且每張都要跟預覽時一樣
（被搬、被改過就要重新預覽）。搬移走圖庫的「搬移」（Handler.file_op）：比較組、Recipe、資源庫封面、精修的底圖跟著改，
同名的自動改名；只是不記進「最近用過的目的地」。

**每一次都記下來、可以復原**（LOG_FILE＝mcp_log.json，狀態檔）：搬了哪些（從哪到哪）、改之前的評分與分級、放進比較組的
哪幾張。復原時，之後又被改過的不動（評分、分級跟 AI 設的不一樣了；圖已經不在 AI 搬去的地方；原位置有同名的檔），
回報幾張沒復原。紀錄記的是路徑（索引重建後編號會變）；圖庫搬移時（file_op、_follow_moves）評分、分級、比較組那幾筆的路徑
跟著改（rename_paths），搬移那幾筆不改。圖庫「⋯」→「AI 整理紀錄」也看得到、按得了復原（/api/ailog，頁面的通行碼）。

**AI 不能丟掉圖**（使用者 2026-11-27 決定）：想丟的放進比較組，由使用者自己在 CoCo 丟。
**分級只能改 AI 看得到的圖**（照分級的設定給縮圖與提示詞的那幾級）：不然 AI 把沒開放的分級改成一般，就看得到使用者不給的東西。
"""

import collections
import json
import os
import re
import secrets
import threading
import time
import traceback
from pathlib import Path

from i18n import tr
from . import compare, eagle, fileops, mcp as M, nsfw, usertags
from .state import C, DB_WRITE_LOCK, SET, THUMB_DIR

LOG_FILE = getattr(C, "MCP_LOG_FILE", None) or (Path(C.DB_PATH).parent / "mcp_log.json")
LOG_KEPT = 50                  # 紀錄留最近幾次
IDS_MAX = 200                  # 評分、分級、比較組一次最多幾張
MOVE_MAX = 500                 # 一次整理最多搬幾張（規劃寫「幾百張」；太多就分批，AI 看得到上限）
GROUPS_MAX = 20                # 一份計畫最多幾組（幾個目的地）
PLAN_TTL = 30 * 60             # 預覽後多久內要執行
PLANS_KEPT = 10
FOLDERS_MAX = 300
STATS_TOP = 30
TAGS_MAX = 100
TAG_WORDS = 5                  # 常見標籤只算 5 個字以內的（再長多半是句子，usertags.candidates 也這樣分）
SIMILAR_MAX = 30
DEPTH_MAX = 8                  # 新建的子資料夾最多幾層

LEVELS = {"general": 0, "sensitive": 1, "restricted": 2, "auto": None}

_LOCK = threading.Lock()       # 紀錄檔（讀、改、存在同一把鎖裡）
_PLANS = {}                    # 預覽過的計畫：編號 → {time, dests, items, used}
_PLAN_LOCK = threading.Lock()


# ---------------------------------------------------------------- 資料夾
def _norm(p):
    return os.path.normcase(os.path.abspath(str(p)))


def _inside(p, root):
    a, r = _norm(p), _norm(root)
    return a == r or a.startswith(r.rstrip("\\/") + os.sep)


def roots():
    """圖庫掃描的資料夾 → [(給 AI 的名稱, Path)]：資料夾名稱，重名的加「 (2)」（照設定的順序，名稱才不會換來換去）"""
    out, used = [], set()
    for r in getattr(C, "SCAN_DIRS", None) or []:
        p = Path(str(r))
        base = p.name or p.drive.rstrip(":") or "folder"
        name, n = base, 2
        while name.lower() in used:
            name, n = f"{base} ({n})", n + 1
        used.add(name.lower())
        out.append((name, p))
    return out


def folder_label(folder, rts=None):
    """硬碟上的資料夾 → 給 AI 的名稱（「outputs/角色/A」）；不在圖庫的資料夾裡回 None。
    根目錄套在另一個裡面時，比較深的那個優先（圖庫的「來源」也是這樣分）"""
    rts = roots() if rts is None else rts
    best = None
    for name, r in rts:
        if _inside(folder, r) and (best is None or len(_norm(r)) > len(_norm(best[1]))):
            best = (name, r)
    if best is None:
        return None
    rel = os.path.relpath(os.path.abspath(str(folder)), os.path.abspath(str(best[1])))   # 保留原本的大小寫
    return best[0] if rel == "." else best[0] + "/" + rel.replace("\\", "/")


_BAD_PART = re.compile(r'[<>:"|?*\x00-\x1f]')
_RESERVED = re.compile(r"(?i)^(con|prn|aux|nul|com[0-9]|lpt[0-9])(\..*)?$")


def resolve_folder(label, rts=None):
    """AI 給的資料夾名稱 → (Path, 整理過的名稱)。只收圖庫的資料夾與它們底下的子資料夾；不對丟 ValueError"""
    raw = label.strip() if isinstance(label, str) else ""
    parts = [x.strip() for x in raw.replace("\\", "/").strip("/").split("/")] if raw else []
    bad = ValueError(tr("srv.mcp.badFolder", name=str(label)[:100]))
    if not parts:
        raise bad
    rts = roots() if rts is None else rts
    root = next(((n, p) for n, p in rts if n.lower() == parts[0].lower()), None)
    sub = parts[1:]
    if root is None or len(sub) > DEPTH_MAX:
        raise bad
    for s in sub:
        # Windows 不能用的名字；結尾的點會被 Windows 吃掉（名字跟 AI 說的不一樣），「.」「..」也是點結尾，一起擋掉
        if not s or len(s) > 100 or _BAD_PART.search(s) or _RESERVED.match(s) or s.endswith("."):
            raise bad
    dest = Path(root[1]).joinpath(*sub)
    try:
        real, real_root = os.path.realpath(dest), os.path.realpath(root[1])
    except (OSError, ValueError):
        raise bad
    # 實際的位置也要在根目錄底下（資料夾連結可能指到別處）；Eagle 檔案庫、CoCo 自己的資料夾不行
    if not _inside(real, real_root) or eagle.library_of(dest) or _inside(dest, C.TRASH_DIR) or _inside(dest, THUMB_DIR):
        raise bad
    return dest, root[0] + ("/" + "/".join(sub) if sub else "")


def _eagle_names(con):
    names = {r[0]: r[1] for r in con.execute("SELECT lib, name FROM eagle_libs")}
    return lambda lib: names.get(lib) or Path(str(lib)).name.rsplit(".library", 1)[0]


def folders(h, data):
    con = h.con
    rts = roots()
    counts, shown, other = collections.Counter(), {}, 0
    for folder, n in con.execute(
            "SELECT folder, COUNT(*) FROM images WHERE path NOT IN (SELECT path FROM eagle) GROUP BY folder"):
        label = folder_label(folder, rts) if folder else None
        if label is None:
            other += n
            continue
        key = label.lower()                   # 索引裡同一個資料夾可能有不同的大小寫
        shown.setdefault(key, label)
        counts[key] += n
    items = sorted(({"folder": shown[k], "images": c} for k, c in counts.items()), key=lambda x: x["folder"].lower())
    root_out = []
    for name, _ in rts:
        low = name.lower()
        root_out.append({"name": name, "images": sum(c for k, c in counts.items() if k == low or k.startswith(low + "/"))})
    lib_name = _eagle_names(con)
    libs = [{"name": lib_name(lib), "images": n, "can_move": False} for lib, n in con.execute(
        "SELECT e.lib, COUNT(*) FROM eagle e JOIN images i ON i.path = e.path GROUP BY e.lib")]
    out = {"roots": root_out, "folders": items[:FOLDERS_MAX], "folders_total": len(items), "eagle_libraries": libs,
           "note": ("Folder names are '<gallery folder>/<subfolder>'. Use them as destinations in organize_preview; "
                    "new subfolders can be created inside these gallery folders. Eagle images cannot be moved."),
           "data_note": M.DATA_NOTE}
    if other:
        out["images_outside_gallery_folders"] = other
    return out


# ---------------------------------------------------------------- 統計
def _top(counter, key):
    return {f"by_{key}": [{"name": k, "images": c} for k, c in counter.most_common(STATS_TOP)],
            f"{key}_distinct": len(counter)}


def stats(h, data):
    cfg = SET.load()
    tags_n = M._int(data, "tags", 40, 0, TAGS_MAX)
    where, args, _ = M.filter_where(data)
    rts = roots()
    con = h.con
    lib_name = _eagle_names(con)
    by = {k: collections.Counter() for k in ("folder", "model", "lora", "month")}
    stars, levels, tags = collections.Counter(), collections.Counter(), collections.Counter()
    total = eagle_n = no_prompt = tag_imgs = 0
    labels = {}
    for r in con.execute(
            f"""SELECT folder, model, loras, mtime, rating, prompt, nsfw, nsfw_mt, nsfw_set,
                       (SELECT lib FROM eagle e WHERE e.path = images.path) AS lib FROM images{where}""", args):
        total += 1
        if r["lib"]:
            eagle_n += 1
            by["folder"][f"Eagle: {lib_name(r['lib'])}"] += 1
        else:
            f = r["folder"] or ""
            if f not in labels:
                labels[f] = folder_label(f, rts) or "(outside the gallery folders)"
            by["folder"][labels[f]] += 1
        if r["model"]:
            by["model"][Path(str(r["model"])).name] += 1
        for x in {x["name"] for x in M._lora_names(r["loras"])}:
            by["lora"][x] += 1
        when = M._when(r["mtime"])
        if when:
            by["month"][when[:7]] += 1
        stars[r["rating"] or 0] += 1
        lv = M.level_of(r)
        levels[M.LEVEL_NAME[lv]] += 1
        prompt = r["prompt"] or ""
        if not prompt.strip():
            no_prompt += 1
        elif tags_n and M.thumb_allowed(lv, cfg):
            # 常見標籤只算使用者開放的分級（沒開放的，提示詞連統計也不給）
            tag_imgs += 1
            for t in set(usertags.prompt_tags(prompt)):          # 標籤庫的鍵：小寫、空白換成底線
                if len(t.split("_")) <= TAG_WORDS:
                    tags[t.replace("_", " ")] += 1
    out = {"total": total}
    for key in ("folder", "model", "lora"):
        out.update(_top(by[key], key))
    out["by_month"] = [{"month": m, "images": c} for m, c in sorted(by["month"].items())]
    out["by_stars"] = {str(s): stars.get(s, 0) for s in range(6)}
    out["by_level"] = {M.LEVEL_NAME[lv]: levels.get(M.LEVEL_NAME[lv], 0) for lv in (0, 1, 2, None)}
    out.update(from_eagle=eagle_n, without_prompt=no_prompt)
    if tags_n:
        out["common_tags"] = [{"tag": t, "images": c} for t, c in tags.most_common(tags_n)]
        out["common_tags_note"] = (f"Comma-separated tags of up to {TAG_WORDS} words, counted over {tag_imgs} images of the "
                                   "content levels the user shares; natural-language prompts mostly do not show up here.")
    out["data_note"] = M.DATA_NOTE
    return out


# ---------------------------------------------------------------- 找相似
def similar(h, data):
    rid = M._int(data, "id", 0, 1, 10 ** 12)
    limit = M._int(data, "limit", 10, 1, SIMILAR_MAX)
    low = M._num(data, "min_similarity")
    if low is not None and not 0 <= low <= 1:
        raise ValueError(tr("srv.mcp.range", name="min_similarity", lo=0, hi=1))
    if h._row(rid) is None:
        raise ValueError(tr("srv.notFound"))
    r = h.explore_search({"id": rid, "scope": "lib", "limit": limit})
    if "error" in r:
        raise ValueError(r["error"])
    hits = [(it["id"], it["sim"]) for it in r.get("items") or []
            if it.get("kind") == "lib" and (low is None or it["sim"] >= low)]
    cfg = SET.load()
    rts = roots()
    items = []
    for i, sim in hits:
        row = h.con.execute(f"SELECT {M.BRIEF_COLS} FROM images WHERE id = ?", (i,)).fetchone()
        if row is not None:
            items.append({**M.brief(row, cfg, rts), "similarity": sim})
    return {"id": rid, "items": items, "note": "similarity: higher is more similar (1 = identical).",
            "data_note": M.DATA_NOTE}


# ---------------------------------------------------------------- 紀錄
def _log_load():
    try:
        d = json.loads(LOG_FILE.read_text(encoding="utf-8"))
        return d if isinstance(d, list) else []
    except (OSError, ValueError):
        return []


def _log_save(d):
    tmp = LOG_FILE.with_name(LOG_FILE.name + ".tmp")
    tmp.write_bytes(json.dumps(d, ensure_ascii=False, indent=1).encode("utf-8"))
    tmp.replace(LOG_FILE)


def _log_add(entry):
    """記一筆，回傳紀錄編號。寫不進去（磁碟滿）時回 None：改都改了，回報時說沒辦法復原"""
    entry = {"id": secrets.token_hex(4), "time": time.time(), **entry}
    try:
        with _LOCK:
            d = _log_load()
            while any(e.get("id") == entry["id"] for e in d):
                entry["id"] = secrets.token_hex(4)
            d.append(entry)
            _log_save(d[-LOG_KEPT:])
    except OSError:
        return None
    return entry["id"]


def _logged(out, log_id):
    if log_id:
        # 按鈕的名稱照介面語言（AI 轉述給使用者），其他是給 AI 讀的英文
        out.update(log_id=log_id, undo=(f"The user can undo this in CoCo (gallery, ⋯ menu → '{tr('ailog.title')}'), or "
                                        "you can call organize_undo with this log_id if the user asks."))
    else:
        out["warning"] = "CoCo could not record this change, so it cannot be undone from CoCo."
    return out


def rename_paths(mapping):
    """圖庫搬移了檔案（file_op、_follow_moves）：紀錄裡評分、分級、比較組記的路徑（path）跟著改。
    搬移那幾筆記的是 from／to，不改：復原時圖已經不在 AI 搬去的地方，就是之後又被搬過，不動"""
    if not mapping:
        return
    low = {str(Path(a)).lower(): b for a, b in mapping.items()}
    with _LOCK:
        d = _log_load()
        changed = False
        for e in d:
            for it in e.get("items") or []:
                nb = low.get(str(Path(str(it.get("path") or ""))).lower())
                if nb:
                    it["path"] = nb
                    changed = True
        if changed:
            try:
                _log_save(d)
            except OSError:
                pass


def log_list():
    """圖庫「⋯」→「AI 整理紀錄」：新的在前"""
    out = []
    for e in reversed(_log_load()):
        x = {"id": e.get("id"), "time": e.get("time"), "kind": e.get("kind"), "n": len(e.get("items") or []),
             "undone": e.get("undone"), "result": e.get("result")}
        if e.get("kind") == "move":
            x["to"] = e.get("to") or []
        elif e.get("kind") == "rate":
            x["stars"] = e.get("stars")
        elif e.get("kind") == "level":
            x["level"] = e.get("level")
        elif e.get("kind") == "compare":
            x["set_name"] = e.get("set_name")
        out.append(x)
    return {"items": out, "enabled": M.enabled()}


def history(h, data):
    """給 AI 看的紀錄（最近 20 筆）"""
    names = {0: "general", 1: "sensitive", 2: "restricted", None: "auto"}
    out = []
    for x in log_list()["items"][:20]:
        y = {"log_id": x["id"], "time": M._when(x["time"]), "kind": x["kind"], "images": x["n"], "undone": bool(x["undone"])}
        if x["kind"] == "move":
            y["to"] = x["to"]
        elif x["kind"] == "rate":
            y["stars"] = x["stars"]
        elif x["kind"] == "level":
            y["level"] = names.get(x["level"], x["level"])
        elif x["kind"] == "compare":
            y["set_name"] = x["set_name"]
        out.append(y)
    return {"items": out}


# ---------------------------------------------------------------- 評分、分級、比較組
def _need_org():
    if not M._opt("MCP_ORGANIZE"):
        raise ValueError(tr("srv.mcp.orgOff"))


def _ids(data, key="ids", most=IDS_MAX):
    v = data.get(key)
    if not isinstance(v, list) or not v:
        raise ValueError(tr("srv.mcp.badArg", name=key))
    if len(v) > most:
        raise ValueError(tr("srv.mcp.range", name=key, lo=1, hi=most))
    out = []
    for x in v:
        if isinstance(x, bool) or not isinstance(x, int):
            raise ValueError(tr("srv.mcp.badArg", name=key))
        if x not in out:
            out.append(x)
    return out


def rate(h, data):
    _need_org()
    ids = _ids(data)
    stars = M._int(data, "stars", None, 0, 5)
    con = h.con
    items, missing = [], 0
    with DB_WRITE_LOCK:
        for i in ids:
            r = con.execute("SELECT path, rating FROM images WHERE id = ?", (i,)).fetchone()
            if r is None:
                missing += 1
                continue
            if (r["rating"] or 0) == stars:
                continue
            items.append({"path": r["path"], "before": r["rating"]})
            con.execute("UPDATE images SET rating = ? WHERE id = ?", (stars, i))
        con.commit()
    out = {"changed": len(items), "unchanged": len(ids) - len(items) - missing, "not_found": missing}
    return _logged(out, _log_add({"kind": "rate", "stars": stars, "items": items})) if items else out


def set_level(h, data):
    _need_org()
    ids = _ids(data)
    name = data.get("level")
    if name not in LEVELS:
        raise ValueError(tr("srv.mcp.badArg", name="level"))
    lv = LEVELS[name]
    cfg = SET.load()
    items, change, hidden, missing = [], [], 0, 0
    for i in ids:
        row = h._row(i)
        if row is None:
            missing += 1
            continue
        if not M.thumb_allowed(M.level_of(row), cfg):
            hidden += 1                      # AI 看不到的圖不能改（改成一般就看得到使用者不給的了）
            continue
        if row["nsfw_set"] == lv:
            continue
        items.append({"path": row["path"], "before": row["nsfw_set"]})
        change.append(i)
    if change:
        nsfw.set_level(h.con, change, lv)
    out = {"changed": len(items), "not_found": missing}
    if hidden:
        out["not_changed_withheld"] = hidden
        out["withheld_note"] = "Images of content levels the user does not share cannot be changed."
    return _logged(out, _log_add({"kind": "level", "level": lv, "items": items})) if items else out


def to_compare(h, data):
    _need_org()
    ids = _ids(data)
    name = M._text(data, "set_name", 80).strip()
    if not name:
        raise ValueError(tr("srv.mcp.badArg", name="set_name"))
    found = [i for i in ids if h.con.execute("SELECT 1 FROM images WHERE id = ?", (i,)).fetchone()]
    if not found:
        raise ValueError(tr("srv.notFound"))     # 找不到圖也不要建一個空的組
    sid = compare.find_by_name(name)
    r = compare.add_images(h.con, sid, found, name)
    added = r.get("added_paths") or []
    out = {"set_name": name, "created": not sid, "added": len(added), "already_in_set": len(found) - len(added),
           "not_found": len(ids) - len(found), "set_size": r.get("count"),
           "note": "The user can open it in CoCo's compare view."}
    if not added:
        return out
    return _logged(out, _log_add({"kind": "compare", "set_id": r["id"], "set_name": name, "created": not sid,
                                  "items": [{"path": p} for p in added]}))


# ---------------------------------------------------------------- 搬移：預覽、執行
def _new_dirs(dest):
    """dest 與它上面還不存在的資料夾（由深到淺），復原時空了就拿掉"""
    out = []
    p = Path(dest)
    while not p.exists() and p != p.parent:
        out.append(str(p))
        p = p.parent
    return out


def preview(h, data):
    _need_org()
    moves = data.get("moves")
    if not isinstance(moves, list) or not moves:
        raise ValueError(tr("srv.mcp.badArg", name="moves"))
    if len(moves) > GROUPS_MAX:
        raise ValueError(tr("srv.mcp.range", name="moves", lo=1, hi=GROUPS_MAX))
    con = h.con
    rts = roots()
    seen, plan, groups, dests = set(), [], [], []
    names = collections.defaultdict(set)          # 目的地 → 這份計畫要放進去的檔名（小寫）
    skipped = {"from_eagle": 0, "not_found": 0, "in_an_earlier_group": 0}
    for gi, g in enumerate(moves):
        if not isinstance(g, dict) or ("ids" in g) == ("filter" in g):
            raise ValueError(tr("srv.mcp.badArg", name=f"moves[{gi}]"))
        dest, label = resolve_folder(g.get("to"), rts)
        if "ids" in g:
            rows = [h._row(i) for i in _ids(g, "ids", MOVE_MAX)]
        else:
            f = g["filter"]
            if not isinstance(f, dict) or not any(f.get(k) not in (None, "", 0, False) for k in M.FILTER_KEYS):
                raise ValueError(tr("srv.mcp.badArg", name=f"moves[{gi}].filter"))
            where, args, _ = M.filter_where(f, rts)
            if con.execute(f"SELECT COUNT(*) FROM images{where}", args).fetchone()[0] > MOVE_MAX:
                raise ValueError(tr("srv.mcp.moveMax", n=MOVE_MAX))
            rows = con.execute(f"SELECT * FROM images{where} ORDER BY mtime", args).fetchall()
        dn = _norm(dest)
        g_out = {"to": label, "new_folder": not dest.is_dir(), "will_move": 0, "already_there": 0,
                 "renamed_for_same_name": 0, "sample_ids": []}
        for row in rows:
            if row is None:
                skipped["not_found"] += 1
                continue
            if row["id"] in seen:
                skipped["in_an_earlier_group"] += 1
                continue
            seen.add(row["id"])
            src = Path(row["path"])
            if eagle.library_of(src):
                skipped["from_eagle"] += 1
                continue
            if _norm(src.parent) == dn:
                g_out["already_there"] += 1
                continue
            low = src.name.lower()
            if low in names[dn] or (dest / src.name).exists():
                g_out["renamed_for_same_name"] += 1   # 跟圖庫的搬移一樣，檔名後面加 _1、_2
            names[dn].add(low)
            plan.append({"id": row["id"], "path": row["path"], "mtime": row["mtime"], "g": gi})
            g_out["will_move"] += 1
            if len(g_out["sample_ids"]) < 5:
                g_out["sample_ids"].append(row["id"])
        if len(plan) > MOVE_MAX:
            raise ValueError(tr("srv.mcp.moveMax", n=MOVE_MAX))
        groups.append(g_out)
        dests.append(label)
    out = {"groups": groups, "total_moving": len(plan), "skipped": {k: v for k, v in skipped.items() if v}}
    if not plan:
        out["note"] = "Nothing to move; no plan was made."
        return out
    pid = secrets.token_hex(4)
    with _PLAN_LOCK:
        _PLANS[pid] = {"time": time.time(), "dests": dests, "items": plan, "used": False}
        for k in sorted(_PLANS, key=lambda k: _PLANS[k]["time"])[:-PLANS_KEPT]:
            _PLANS.pop(k, None)
    out.update(plan_id=pid, expires_in_minutes=PLAN_TTL // 60,
               next=("Show this preview to the user (each destination folder and how many images go there) and ask "
                     "for approval. Call organize_apply with this plan_id only after the user agrees."))
    return out


def apply(h, data):
    _need_org()
    pid = str(data.get("plan_id") or "")
    with _PLAN_LOCK:
        plan = _PLANS.get(pid)
        if not plan or time.time() - plan["time"] > PLAN_TTL:
            _PLANS.pop(pid, None)
            raise ValueError(tr("srv.mcp.noPlan"))
        if plan["used"]:
            raise ValueError(tr("srv.mcp.planUsed"))
        plan["used"] = True                     # 同一份不會被執行兩次（兩個請求同時來也一樣）
    try:
        changed = 0
        for it in plan["items"]:
            row = h._row(it["id"])
            if row is None or row["path"] != it["path"] or row["mtime"] != it["mtime"] or not Path(it["path"]).is_file():
                changed += 1
        if changed:
            raise ValueError(tr("srv.mcp.planStale", n=changed))
        rts = roots()
        dests = [resolve_folder(label, rts)[0] for label in plan["dests"]]      # 設定改過（拿掉了根目錄）就不搬
    except ValueError:
        with _PLAN_LOCK:
            _PLANS.pop(pid, None)
        raise
    new_dirs = []
    for d in dests:
        new_dirs += [x for x in _new_dirs(d) if x not in new_dirs]
    moved, failed, to = [], [], []
    for gi, (dest, label) in enumerate(zip(dests, plan["dests"])):
        items = [it for it in plan["items"] if it["g"] == gi]
        if not items:
            continue
        r = h.file_op({"mode": "move", "ids": [it["id"] for it in items], "dest": str(dest)}, remember=False)
        n = 0
        for it in items:
            row = None if "error" in r else h._row(it["id"])
            if row is not None and row["path"] != it["path"]:
                moved.append({"from": it["path"], "to": row["path"]})
                n += 1
            else:
                failed.append(Path(it["path"]).name)      # 錯誤訊息可能帶完整路徑，只給檔名
        if n:
            to.append({"to": label, "n": n})
    new_dirs.sort(key=lambda x: -len(x))
    out = {"moved": len(moved), "failed": len(failed)}
    if failed:
        out["failed_files"] = failed[:10]
    if not moved:
        return out
    return _logged(out, _log_add({"kind": "move", "to": to, "dirs": [d for d in new_dirs if Path(d).is_dir()],
                                  "items": moved}))


# ---------------------------------------------------------------- 復原
def _row_at(con, path):
    r = con.execute("SELECT * FROM images WHERE path = ?", (str(path),)).fetchone()
    if r is None:
        r = con.execute("SELECT * FROM images WHERE lower(path) = lower(?)", (str(path),)).fetchone()
    return r


def _undo_rate(h, e):
    con, ok, skip = h.con, 0, 0
    with DB_WRITE_LOCK:
        for it in e.get("items") or []:
            r = _row_at(con, it["path"])
            if r is None or (r["rating"] or 0) != e.get("stars"):
                skip += 1                       # 不在了，或之後又被評過：不動
                continue
            con.execute("UPDATE images SET rating = ? WHERE id = ?", (it.get("before"), r["id"]))
            ok += 1
        con.commit()
    return ok, skip


def _undo_level(h, e):
    back = collections.defaultdict(list)
    skip = 0
    for it in e.get("items") or []:
        r = _row_at(h.con, it["path"])
        if r is None or r["nsfw_set"] != e.get("level"):
            skip += 1
            continue
        back[it.get("before")].append(r["id"])
    for before, ids in back.items():
        nsfw.set_level(h.con, ids, before)
    return sum(len(v) for v in back.values()), skip


def _undo_compare(h, e):
    paths = [it["path"] for it in e.get("items") or []]
    n = compare.remove_paths(e.get("set_id"), paths, drop_empty=bool(e.get("created")))
    return n, len(paths) - n


def _undo_move(h, e):
    rts = roots()
    moved, skip = {}, 0
    for it in e.get("items") or []:
        src, dst = Path(it["to"]), Path(it["from"])
        # 圖不在 AI 搬去的地方（之後又被搬、被丟）、圖庫已經沒有這張、原位置已經不在圖庫的資料夾裡：不動。
        # 原位置有同名的檔（圖或標籤檔）也不動：fileops.transfer 不蓋掉任何檔，一組裡有一個搬不了就整組維持原狀
        if not src.is_file() or folder_label(dst.parent, rts) is None or _row_at(h.con, src) is None:
            skip += 1
            continue
        pairs = [(src, dst)] + [(x, dst.with_suffix(x.suffix)) for x in fileops.companions(src)]
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            fileops.transfer(pairs, "move")
        except Exception:
            skip += 1
            continue
        moved[str(src)] = str(dst)
    h._follow_moves(moved)                      # 索引、比較組、Recipe、封面、精修的底圖跟著改（跟圖庫的搬移一樣）
    for d in e.get("dirs") or []:               # 整理時新建、現在空了的資料夾拿掉（只拿掉空的）
        try:
            os.rmdir(d)
        except OSError:
            pass
    return len(moved), skip


_UNDO = {"rate": _undo_rate, "level": _undo_level, "compare": _undo_compare, "move": _undo_move}


def undo(h, log_id=""):
    """復原一筆（沒給編號：最近一筆還沒復原的）。回傳 {log_id, restored, not_restored}"""
    with _LOCK:
        d = _log_load()
        todo = [e for e in d if not e.get("undone")]
        e = next((x for x in d if x.get("id") == log_id), None) if log_id else (todo[-1] if todo else None)
        if e is None or e.get("kind") not in _UNDO:
            raise ValueError(tr("srv.mcp.noLog"))
        if e.get("undone"):
            raise ValueError(tr("srv.mcp.undone"))
        e["undone"] = time.time()               # 先記下來：同一筆不會被復原兩次（兩個請求同時來也一樣）
        _log_save(d)
    try:
        ok, skip = _UNDO[e["kind"]](h, e)
        result = {"restored": ok, "skipped": skip}
    except Exception:
        # 做到一半出錯：改回還沒復原，讓使用者再按一次（已經復原的那幾張再做一次會被當成「之後又改過」略過）
        traceback.print_exc()
        result = None
    with _LOCK:
        d = _log_load()
        for x in d:
            if x.get("id") == e["id"]:
                if result is None:
                    x.pop("undone", None)
                else:
                    x["result"] = result
        try:
            _log_save(d)
        except OSError:
            pass
    if result is None:
        raise ValueError(tr("srv.mcp.undoFail"))
    return {"log_id": e["id"], "restored": ok, "not_restored": skip}


def ai_undo(h, data):
    _need_org()
    log_id = data.get("log_id")
    if log_id is not None and not isinstance(log_id, str):
        raise ValueError(tr("srv.mcp.badArg", name="log_id"))
    out = undo(h, log_id or "")
    if out["not_restored"]:
        out["note"] = ("Images changed again since then, or a file with the same name now exists in the original "
                       "folder, were left as they are.")
    return out


TOOLS = {"folders": folders, "stats": stats, "similar": similar, "rate": rate, "level": set_level, "compare": to_compare,
         "preview": preview, "apply": apply, "history": history, "undo": ai_undo}
